"""Watches one run and writes down everything that happens, so a screen can show it.

The agent does not know it is being watched. It gets the same three things as always (the
notebook, the web client and the AI model), each inside a thin wrapper that notes what passes
through and then hands it on. A run works in the background, and can be stopped from outside.
"""
import hashlib
import json
import os
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import tracing
from .agent import Stopped, investigate
from .gateway import SECRET_FIELDS
from .model import CHEAPEST, Model, Rehearsal
from .prompts import SPECIALISTS
from .snapshot import clear_matches, find_candidates, take_snapshot, TakeSnapshot
from .sources import HttpClient, Phabricator
from .storage import open_store
from .tools import Context, NoArguments, read_ticket

RUNS = Path(__file__).resolve().parent.parent / "data" / "runs"
# The last four are from older designs, so that old runs can still be opened.
PURPOSE = {"Turn": "Investigate", "Report": "Write the report", "Review": "Check the report", "NextMove": "Choose the next question",
           "Plan": "Planner", "Decision": "Coordinator", "Step": "Specialist"}
STAGE = {"Turn": "investigate", "Report": "write", "Review": "check"}
HERE = Path(__file__).resolve().parent
PREVIEW = 4000  # characters of each raw reply that are kept to look at


def code_version():
    """Changes when code that shapes the AI's input or answer changes. It tells whether two runs can be compared."""
    files = ("agent.py", "prompts.py", "gateway.py", "model.py", "snapshot.py", "sources.py", "tools.py")
    return hashlib.sha256(b"".join((HERE / name).read_bytes() for name in files)).hexdigest()[:6]


def hidden(value):
    """Takes keys and email addresses out of everything, however deep it is."""
    if isinstance(value, str):
        return tracing.hide(value)
    if isinstance(value, dict):
        return {k: hidden(v) for k, v in value.items()}
    return [hidden(v) for v in value] if isinstance(value, (list, tuple)) else value


class Run:
    """One run, and the list of events that a screen reads."""

    # Older files do not have these
    purpose, learned, models, tier, version, team = "", "", [], "", "unknown", False

    def __init__(self, ticket, as_of, paid, max_steps, max_cost, folder=RUNS, purpose=""):
        self.ticket, self.as_of, self.paid, self.max_steps, self.max_cost = ticket, as_of, paid, max_steps, max_cost
        self.purpose, self.learned = purpose, ""  # why you ran it, and what you saw
        self.models, self.tier, self.version = [], "", code_version()
        self.started, self.ended = time.time(), None
        self.status, self.stage, self.error, self.report = "running", "ticket", None, None
        self.saved = False  # True once everything is over and on disk
        self.waiting_since = None  # set while we wait for the AI
        self.events, self.stop_asked = [], False
        self.file = Path(folder) / f"{datetime.now():%Y-%m-%d_%H%M%S}_{ticket}_{'paid' if paid else 'free'}.json"

    def note(self, kind, **details):
        self.events.append({"kind": kind, "at": time.time(), **hidden(details)})

    def stop(self):
        self.stop_asked = True

    def save(self):
        kept = {k: v for k, v in vars(self).items() if k not in ("file", "stop_asked", "waiting_since", "saved")}
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps(hidden(kept), default=str, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, file):
        run = cls.__new__(cls)
        vars(run).update(json.loads(Path(file).read_text(encoding="utf-8")), file=Path(file), stop_asked=False, waiting_since=None, saved=True)
        if run.status == "running":  # the app was closed in the middle of it
            run.status, run.ended = "interrupted", run.events[-1]["at"] if run.events else run.started
        return run


# ---------------------------------------------------------------- The three wrappers


class WatchedWeb:
    """The web client. Notes each raw reply before anything is cleaned."""

    def __init__(self, http, run):
        self.http, self.run = http, run

    def request(self, method, url, params=None, data=None):
        started = time.monotonic()
        reply = self.http.request(method, url, params=params, data=data)
        pairs = params or data or {}
        pairs = pairs.items() if isinstance(pairs, dict) else pairs
        text = reply.content.decode("utf-8", "replace")
        self.run.note("web", url=url, sent={str(k): str(v) for k, v in pairs if k not in SECRET_FIELDS},
                      size=len(text), preview=text[:PREVIEW], seconds=round(time.monotonic() - started, 2))
        return reply


class WatchedStore:
    """The notebook. Notes each piece of evidence and each finished question."""

    def __init__(self, store, run):
        self.store, self.run, self.noted = store, run, set()

    def __getattr__(self, name):
        return getattr(self.store, name)

    def evidence(self, case_id, numbers=None):
        """Also notes what an earlier attempt or an earlier report found, because this run builds on it."""
        rows = self.store.evidence(case_id, numbers)
        for row in rows:
            if row["number"] not in self.noted:
                self._note(row)
        return rows

    def save_evidence(self, case_id, version_id, item):
        row = self.store.save_evidence(case_id, version_id, item)
        self._note(row)
        return row

    def _note(self, row):
        self.noted.add(row["number"])
        self.run.note("evidence", id=f"E{row['number']}", source=row["source"], claimed=row["kind"] == "claimed",
                      quality=row["quality"], text=row["summary"], link=row["link"])

    def save_step(self, version_id, tool, arguments, status, seconds, message=None, evidence=()):
        self.store.save_step(version_id, tool, arguments, status, seconds, message, evidence)
        self.run.note("question", tool=tool, arguments=arguments, status=status, message=message,
                      evidence=list(evidence), seconds=round(seconds, 2))


def conversation(messages):
    """A conversation as text, the way a person would like to read it."""
    parts = []
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            parts.append(f"===== THE AI ASKS: {call['name']}\n{json.dumps(call['args'], indent=1, ensure_ascii=False)}")
        if message.type != "ai":
            parts.append(f"===== {'THE TOOL ANSWERS' if message.type == 'tool' else 'WE SAY'}\n{message.content}")
    return "\n\n".join(parts)


class WatchedAI:
    """The AI model. Notes the exact prompt, the exact answer, the tokens and the cost.
    It is also where Stop takes effect: after Stop, no new AI call can start."""

    def __init__(self, model, run):
        self.model, self.run, self.name = model, run, model.name

    def ask(self, rules, question, shape):
        note = {"purpose": shape.__name__, "model": self.name, "rules": rules, "prompt": question, "form": shape.model_json_schema()}
        return self._watched(shape.__name__, note, lambda: self.model.ask(rules, question, shape), lambda answer: answer.model_dump())

    def choose(self, messages, tools, only=None):
        rules, *talk = messages
        note = {"purpose": "Turn", "model": self.name, "rules": rules.content, "prompt": conversation(talk),
                "form": {"must use": only or "any tool", "tools": tools}}

        def read(reply):
            call = reply.tool_calls[0] if reply.tool_calls else {"name": "", "args": {}}
            return {"tool": call["name"], "arguments": call["args"]}
        return self._watched("Turn", note, lambda: self.model.choose(messages, tools, only), read)

    def _watched(self, kind, note, call, read):
        run = self.run
        if run.stop_asked:
            raise Stopped("Stopped by you, before the next AI call")
        run.stage, run.waiting_since, started = STAGE[kind], time.time(), time.monotonic()
        try:
            answer, cost = call()
        except Exception as error:
            run.note("ai", **note, answer=None, error=f"{type(error).__name__}: {error}"[:1000], cost=0, tokens={},
                     seconds=round(time.monotonic() - started, 2))
            raise
        finally:
            run.waiting_since = None
        run.note("ai", **note, answer=read(answer), error=None, cost=cost, tokens=getattr(self.model, "last_usage", None) or {},
                 seconds=round(time.monotonic() - started, 2))
        if kind == "Turn" and read(answer)["tool"] != "conclude":
            run.stage = "tool"
        run.save()  # paid for, so keep it even if the laptop is closed now
        return answer, cost


# ---------------------------------------------------------------- Starting

_one_at_a_time = threading.Lock()
current = None  # the latest run of this program. It survives a page refresh


def all_runs(folder=RUNS, archived=False):
    """Every run on file, newest first. A file that cannot be read is left out.
    Runs that you moved into a folder inside data/runs are not listed, but archived=True finds them too, because their money is spent."""
    runs = []
    for file in sorted(Path(folder).glob("**/*.json" if archived else "*.json"), key=lambda f: f.name, reverse=True):
        try:
            runs.append(Run.load(file))
        except (ValueError, KeyError, AttributeError, TypeError):
            pass
    return runs


def spent(runs):
    return sum(totals(run.events)["cost"] for run in runs)


def total_limit():
    return float(os.environ.get("MAX_TOTAL", 1.00))


def web_client():
    return HttpClient(f"incident-investigator/0.1 (personal research project; {os.environ['CONTACT_EMAIL']})")


def opened_at(ticket):
    """When the ticket was opened. A run looks at the world as it was then, so the later fix can never help it."""
    task = Phabricator(web_client(), os.environ["PHABRICATOR_TOKEN"]).ticket(ticket)
    return datetime.fromtimestamp(task["fields"]["dateCreated"], timezone.utc).replace(second=59)


# ---------------------------------------------------------------- The exam: the same runs, one ticket after another

EXAM = HERE.parent / "exam.json"  # ticket numbers only. What the engineers found is in answers/, which no run ever reads
queue = []  # tickets that still have to run


def exam_tickets():
    return json.loads(EXAM.read_text(encoding="utf-8")) if EXAM.exists() else []


def start_exam(tickets, paid=False, approved=False, max_steps=20, max_cost=0.05, folder=RUNS, purpose="Exam", pause=1.0, key=None, team=False):
    """Runs the tickets one by one in the background. One that fails does not end the exam. Stop ends all of it."""
    if paid and not approved:
        raise PermissionError("A person must approve the spending first")
    if paid and spent(all_runs(folder, archived=True)) + max_cost * len(tickets) > total_limit():
        raise RuntimeError(f"All runs together may cost ${total_limit():.2f}, and this exam could go over. To allow more, raise MAX_TOTAL in .env")
    if queue or (current and current.status == "running"):
        raise RuntimeError("Another run is still going")
    queue[:] = tickets

    def work():
        while queue:
            ticket = queue[0]
            try:
                run = start(ticket, opened_at(ticket), paid, approved, max_steps=max(max_steps, 28) if team else max_steps, max_cost=max_cost, folder=folder, purpose=purpose, key=key, team=team)
            except Exception as problem:  # such as a ticket that cannot be read
                skipped[ticket] = tracing.hide(f"{type(problem).__name__}: {str(problem)[:300]}")
            else:
                skipped.pop(ticket, None)
                while not run.saved:
                    time.sleep(pause)
                if run.stop_asked:
                    queue.clear()
                    return
            if queue:
                queue.pop(0)
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


skipped = {}  # ticket: why it could not start


def start(ticket, as_of, paid=False, approved=False, keep=False, max_steps=20, max_cost=0.05, folder=RUNS, purpose="", say=None, model=None, key=None, team=False):
    """Starts a run in the background and returns it at once. keep=True saves it in DATABASE_URL.
    key: the key of the AI company for this run only. It stays in memory, is never written down, and is gone when the run ends."""
    global current
    if paid and not approved:
        raise PermissionError("A person must approve the spending first")
    if paid and spent(all_runs(folder, archived=True)) + max_cost > total_limit():
        raise RuntimeError(f"All runs together may cost ${total_limit():.2f}. This one could go over. To allow more, raise MAX_TOTAL in .env")
    with _one_at_a_time:
        if current and current.status == "running":
            raise RuntimeError("Another run is still going")
        current = Run(ticket, as_of, paid, max_steps, max_cost, folder, purpose)
        current.team = bool(team and paid)  # the free script plays one investigator
        current.chosen_model = model or os.environ.get("AI_MODEL", CHEAPEST)
    threading.Thread(target=_work, args=(current, keep, say or (lambda _: None), key), daemon=True).start()
    return current


def _work(run, keep, say, key=None):
    def tell(text):
        run.note("said", text=str(text).strip())
        say(text)

    store = None
    try:
        store = open_store(os.environ["DATABASE_URL"] if keep else "memory://")
        store.set_up()
        http = web_client()
        if run.paid:
            tier = os.environ.get("AI_TIER", "flex")
            options = {"api_key": key} if key else {}
            model = Model(run.chosen_model, tier, **options)
            # A key only works at its own company, so with a typed key the same model also does the checking.
            checker = Model(run.chosen_model if key else os.environ.get("AI_CHECKER", CHEAPEST), tier, **options)
        else:
            tier, model = "", Rehearsal(run.as_of)
            checker = model
        run.models, run.tier = [model.name, checker.name], tier
        _, run.report = investigate(
            WatchedStore(store, run), WatchedWeb(http, run), run.ticket, run.as_of, os.environ["PHABRICATOR_TOKEN"],
            WatchedAI(model, run), WatchedAI(checker, run), run.max_steps, run.max_cost, say=tell, team=run.team)
        run.status, run.stage = "finished", "done"
    except Stopped as reason:
        run.status, run.error = "stopped", str(reason)
    except Exception as error:
        run.status, run.error = "failed", tracing.hide(f"{type(error).__name__}: {str(error)[:800]}")
    finally:
        if store:
            store.close()
        tracing.flush()
        run.ended = time.time()
        run.save()
        run.saved = True


# ---------------------------------------------------------------- The snapshot on its own: no AI, no database

SNAPSHOTS = RUNS.parent / "snapshots"


def snapshot(ticket, as_of, service=None, say=lambda text: None, folder=SNAPSHOTS):
    """Reads the ticket, finds the service, does the standard tests and keeps the result in a file."""
    http = web_client()
    started, context = time.time(), Context(http, ticket, as_of, os.environ["PHABRICATOR_TOKEN"])
    say("Reading the ticket")
    text = read_ticket(context, NoArguments())[0].summary
    say("Finding out which service it is about")
    candidates = find_candidates(context, text)
    service = service or next(iter(clear_matches(candidates, text)), None)
    found = []
    if service:
        say(f"Checking the vital signs of {service}, and what changed. This takes one to two minutes")
        found = take_snapshot(context, TakeSnapshot(service=service))
    result = hidden({"ticket": ticket, "as_of": str(as_of), "taken": started, "seconds": round(time.time() - started), "ticket_text": text,
                     "candidates": candidates, "service": service, "requests": http.requests_made,
                     "evidence": [e.model_dump(mode="json") for e in found]})
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{datetime.now():%Y-%m-%d_%H%M%S}_{ticket}_{service or 'unknown'}.json").write_text(json.dumps(result), encoding="utf-8")
    return result


@contextmanager
def database():
    """The database of DATABASE_URL, closed again afterwards."""
    store = open_store(os.environ["DATABASE_URL"])
    try:
        store.set_up()
        yield store
    finally:
        store.close()


# ---------------------------------------------------------------- Reading a run

def laps(events):
    """Groups the events: the ticket first, then one group for each AI call and what it led to."""
    groups = [{"ai": None, "web": [], "evidence": [], "question": None}]
    for event in events:
        if event["kind"] == "ai":
            groups.append({"ai": event, "web": [], "evidence": [], "question": None})
        elif event["kind"] in ("web", "evidence"):
            groups[-1][event["kind"]].append(event)
        elif event["kind"] == "question":
            groups[-1]["question"] = event
    return groups


def totals(events):
    calls = [e for e in events if e["kind"] == "ai"]
    return {"calls": len(calls), "questions": sum(e["kind"] == "question" for e in events),
            "cost": sum(e["cost"] for e in calls),
            **{k: sum(e["tokens"].get(k, 0) for e in calls) for k in ("in", "reused", "out", "thinking")}}


def carried_on(run):
    """True if this run only finished an earlier one, so it does not show the whole investigation."""
    return any(e["kind"] == "said" and e["text"].startswith("Carrying on") for e in run.events)


def same_run(runs, ticket, as_of, model, version):
    """A finished paid run with the same ticket, time, model and code. Paying again would teach us little."""
    return next((r for r in runs if r.paid and r.status == "finished" and not carried_on(r) and r.ticket == ticket
                 and str(r.as_of) == str(as_of) and model in r.models and r.version == version), None)


def outline(run):
    """One line about a run, for comparing runs."""
    sums, used = totals(run.events), {}
    for event in run.events:
        if event["kind"] == "question" and event["status"] == "ok":
            used[event["tool"]] = used.get(event["tool"], 0) + 1
    opened = [str(e["arguments"].get("number")) for e in run.events
              if e["kind"] == "question" and e["tool"] == "read_change" and e["status"] == "ok"]
    models = run.models or sorted({e["model"] for e in run.events if e["kind"] == "ai"})
    causes = (run.report or {}).get("causes") or []
    return {"When": datetime.fromtimestamp(run.started), "Ticket": run.ticket, "Why I ran it": run.purpose,
            "What I learned": run.learned, "Cost": sums["cost"], "AI calls": sums["calls"], "Tool calls": sums["questions"],
            "Sent": sums["in"], "Reused": sums["reused"], "Written": sums["out"], "Thinking": sums["thinking"],
            "Result": f"{causes[0]['confidence']}: {causes[0]['cause']}" if causes else "no cause" if run.report else run.status,
            "Tools used": ", ".join(f"{tool} {n}" for tool, n in used.items()), "Changes opened": ", ".join(opened),
            "Model": ", ".join(sorted({m.split(":")[-1] for m in models})), "Tier": run.tier, "Code": run.version,
            "Finished an earlier run": carried_on(run)}


MODEL_NAMES = {"openai:gpt-6-luna": "GPT-6 Luna"}


def model_name(model):
    return MODEL_NAMES.get(model) or model.split(":")[-1].replace("-", " ").title()


def trail(run):
    """The steps of a run in plain fields, also while it is still going on: who did it, what they learned, and what they did next."""
    steps = []
    for lap in laps(run.events):
        ai, question = lap["ai"], lap["question"]
        if not ai or ai["purpose"] != "Turn" or not ai["answer"]:
            continue
        tools = {t["name"] for t in ai["form"].get("tools", ())} if isinstance(ai["form"], dict) else set()
        who = "Lead" if tools & set(SPECIALISTS) else next((s["title"] for s in SPECIALISTS.values() if "report_back" in tools and set(s["tools"]) <= tools), "")
        tool, given = ai["answer"]["tool"], ai["answer"]["arguments"]
        if tool in SPECIALISTS:
            steps.append({"agent": who, "learned": given.get("learned", ""), "theory": given.get("theory", ""), "tool": f"asks the {SPECIALISTS[tool]['title']}:",
                          "arguments": given.get("question", ""), "evidence": []})
        elif tool == "report_back":
            steps.append({"agent": who, "learned": given.get("answer", ""), "theory": "", "tool": "reports back to the lead", "arguments": "",
                          "evidence": given.get("evidence", [])})
        elif question and "theory" in given:
            steps.append({"agent": who, "learned": given["learned"], "theory": given["theory"], "tool": question["tool"],
                          "arguments": json.dumps(question["arguments"]), "evidence": question["evidence"]})
    return steps


def for_website(run):
    """What the website shows of a finished run: the report, the steps and the evidence, but no prompts and no raw replies."""
    if not run.report or not run.paid:
        raise ValueError("Only a finished run of an AI can go on the website")
    evidence = {e["id"]: {**{k: e[k] for k in ("source", "claimed", "quality", "link")}, "text": e["text"][:8000]} for e in run.events if e["kind"] == "evidence"}
    ticket = next((e["text"] for e in evidence.values() if e["source"] == "ticket"), "")
    model, sums = (run.models or [next(e["model"] for e in run.events if e["kind"] == "ai")])[0], totals(run.events)
    return hidden({"id": f"{run.ticket}-{int(run.started)}", "ticket": run.ticket, "title": ticket.split("\n")[0][:200] or run.ticket, "as_of": str(run.as_of)[:16],
                   "model": model, "model_name": model_name(model) + (", team" if run.team else ""), "started": run.started, "seconds": round(run.ended - run.started), "cost_usd": round(sums["cost"], 4),
                   "tool_calls": sums["questions"], "report": {k: run.report.get(k, []) for k in ("summary", "findings", "causes", "timeline", "could_not_check", "next_steps", "kind")},
                   "steps": trail(run), "evidence": evidence})


def prompt_parts(rules, prompt, tools=()):
    """What fills a prompt, as (name, number of characters). The parts add up to the whole.
    tools: the tools that were sent beside the prompt, for the turns of the investigator."""
    inside = len(rules) - rules.find("\n\nTools:\n") if "\n\nTools:\n" in rules else 0
    parts = [("Rules", len(rules) - inside), ("List of tools", inside or (len(json.dumps(tools)) if tools else 0))]
    rest = len(prompt)
    for block in re.finditer(r'<evidence id="(E\d+)" source="([^"]*)".*?</evidence>', prompt, re.DOTALL):
        parts.append((f"{block[1]} {block[2]}", len(block[0])))
        rest -= len(block[0])
    for name, opening in (("Questions so far", "Questions so far:\n"), ("Possible causes so far", "Possible causes so far:\n")):
        found = re.search(rf"^{re.escape(opening)}.*?(?=\n\n|\Z)", prompt, re.DOTALL | re.MULTILINE)
        if found:
            parts.append((name, len(found[0])))
            rest -= len(found[0])
    return [p for p in [*parts, ("Everything else", rest)] if p[1]]
