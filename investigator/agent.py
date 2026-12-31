"""The flow: make a map, investigate, write, check.

  prepare -> investigate -> use_tool -> investigate ... -> write -> check

The map is made by our code, without AI. It only helps to choose a direction. The investigator is one AI
in one conversation, with real tool calling: it asks, reads the answer, and decides what to look at next.
With team=True it leads three specialists instead of using the tools itself. Each specialist (Grafana, Gerrit, deployments) is an AI
in a short conversation of its own, with only the tools of its system. The rest of the flow is the same.
Our code decides everything else: when it may stop, what it may spend, which evidence exists and what is
allowed into the report. What the AI is told is in prompts.py.
"""
import json
from datetime import timezone
from typing import TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from . import tracing
from .gateway import Gateway
from .prompts import (CHECKER, INVESTIGATOR, LAST_CALL, LOOK_FURTHER, QUESTIONS, REPORT_BACK, SPECIALIST, SPECIALISTS, TEAM, THOUGHTS, WRITER, Conclusion,
                      Report, Review, SpecialistAnswer)
from .snapshot import clear_matches, find_candidates

METRICS, CHANGES = ("find_service", "read_metric", "search_alarms"), ("search_deployments", "search_changes", "read_change", "explain_deployment")
INVESTIGATORS_TOOLS = (*METRICS, *CHANGES, "read_file", "take_snapshot")
CONCLUDE = "conclude"
OWN_ANSWERS = 4     # how many useful tool answers of its own the investigator needs, besides the map
MOST_MAPS = 3       # how many names our code tries, until it finds one with measurements
SPECIALIST_TURNS = 5  # AI calls that a specialist gets for one question. The last one must be the answer
MOST_REFUSALS = 3   # how often our code may send it back


class State(TypedDict, total=False):
    evidence: list[str]            # IDs, in the order they were found
    starter: list[str]             # the ticket and the map: what it was given, not what it found
    log: list[dict]                # every tool call so far, with its outcome
    messages: list[AnyMessage]     # the conversation with the investigator
    refusals: int
    conclusion: dict
    draft: dict
    report: dict
    spent: float


class Stopped(RuntimeError):
    """A person pressed Stop. This is the only problem that ends an investigation without a report."""


NOT_REACHED = "The AI stopped answering, so this question was not finished"


def unfinished_conclusion():
    return {**{name: {"answer": NOT_REACHED, "evidence": [], "could_not_check": NOT_REACHED} for name in QUESTIONS},
            "kind": "incident", "kind_reason": NOT_REACHED, "theories": []}


def plain_report(conclusion, problem):
    """The report that our own code writes when the AI writer cannot be reached. It only repeats what the investigator concluded."""
    answers = [f"{conclusion[name]['answer']}" for name in ("health", "start") if conclusion[name]["evidence"]]
    findings = [{"about": about, "fact": conclusion[name]["answer"], "evidence": conclusion[name]["evidence"]}
                for name, about in (("health", "broken"), ("start", "since when"), ("changes", "changed")) if conclusion[name]["evidence"]]
    causes = [{"cause": t["theory"], "confidence": "low", "explanation": "A theory of the investigator. No report was written about it.",
               "evidence": t["evidence_for"]} for t in conclusion["theories"] if t["status"] in ("likely", "possible") and t["evidence_for"]]
    return {"summary": " ".join(answers) or "The investigation was not finished. The evidence that was collected is in the steps.", "findings": findings, "causes": causes[:3],
            "timeline": [], "could_not_check": [f"The report was put together without the AI writer: {problem}"],
            "next_steps": ["Read the evidence of the steps, or run this ticket again"], "changed_since_last": ""}


class Agent:
    def __init__(self, store, gateway, model, checker, previous=None, max_cost=0.05, say=print, service=None, team=False):
        self.team = team
        self.store, self.gateway, self.model, self.checker = store, gateway, model, checker
        self.previous, self.max_cost, self.say, self.service = previous, max_cost, say, service
        graph = StateGraph(State)
        for step in (self.prepare, self.investigate, self.use_tool, self.write, self.check):
            graph.add_node(step.__name__, step)
        graph.add_edge(START, "prepare")
        graph.add_edge("prepare", "investigate")
        graph.add_conditional_edges("investigate", lambda state: "write" if state.get("conclusion") else "use_tool", ["use_tool", "write"])
        graph.add_edge("use_tool", "investigate")
        graph.add_edge("write", "check")
        graph.add_edge("check", END)
        self.graph = graph.compile(checkpointer=store.checkpoints())
        self.config = {"configurable": {"thread_id": f"{'team' if team else 'solo'}-version-{gateway.version['id']}"}, "recursion_limit": 200}

    def unfinished(self):
        """True if an earlier run of this version stopped part-way."""
        return bool(self.graph.get_state(self.config).next)

    def run(self):
        # With saved progress, None means: carry on from the last finished step.
        config = {**self.config, "callbacks": tracing.callbacks()}
        report = self.graph.invoke(None if self.unfinished() else {}, config)["report"]
        self.store.checkpoints().delete_thread(self.config["configurable"]["thread_id"])  # only needed to carry on after a stop
        return report

    # ------------------------------------------------ The steps. Each returns only what it changed, and LangGraph saves that.

    def prepare(self, _):
        """No AI. Reads the ticket, finds the service, and makes the map."""
        self.say("Reading the ticket")
        answer = self._use("read_ticket", {})
        if answer["status"] != "ok":
            raise RuntimeError(f"The ticket could not be read. {answer['message']}")
        log, names, weak = [self._entry("read_ticket", {}, answer)], [self.service] if self.service else [], []
        if not names:
            try:
                ranked = find_candidates(self.gateway.context, answer["evidence"][0]["summary"])
                names = clear_matches(ranked, answer["evidence"][0]["summary"])
                weak = [name for name, *_ in ranked if name not in names]
            except Exception as error:  # without a map the investigation is harder, but possible
                self.say(f"The service names could not be read: {type(error).__name__}")
        for service in names[:MOST_MAPS]:
            self.say(f"Making the map of {service}, which takes about a minute")
            made = self._use("take_snapshot", {"service": service})
            log.append(self._entry("take_snapshot", {"service": service}, made))
            if any(e["source"] == "vital signs" and e["quality"] != "empty" for e in made["evidence"]):
                break  # something is measured under this name. If nothing is, it is probably the wrong name, so try the next one
        tried = [entry["arguments"]["service"] for entry in log[1:]]
        others = [n for n in names[:8] if n not in tried]
        found = log[0]["evidence"] + (log[-1]["evidence"] if tried else [])
        known = list(self.previous["evidence"]) if self.previous else []
        ids = list(dict.fromkeys(known + found))
        start = "\n\n".join(filter(None, [
            f"Ticket {self.gateway.context.ticket}. The time now is {self.gateway.context.as_of:%Y-%m-%d %H:%M} UTC.", self._previous(),
            "The ticket:\n" + self._evidence(log[0]["evidence"]),
            "The map, only a starting point:\n" + self._evidence(log[-1]["evidence"]) if tried and log[-1]["evidence"] else
            "There is no map, because no service clearly fits this ticket. It may not be about a service at all. If it is an incident, find out which "
            "service is meant: search_alarms without words shows everything that went off in the hours before the ticket."
            + (f" Names that share only a common word with the ticket, so probably not meant: {', '.join(weak[:5])}." if weak else ""),
            f"The program chose '{tried[-1]}' only because its name shares words with the ticket. Other names that do: "
            f"{', '.join(others)}. If one of them fits the ticket better, start there with take_snapshot." if tried and others else "",
            "The five questions to answer in the end:\n" + "\n".join(f"- {name}: {text}" for name, text in QUESTIONS.items()),
            f"You can use {self.gateway.max_steps - len(log)} tool calls."]))
        return {"evidence": ids, "starter": found, "log": log, "refusals": 0, "spent": 0.0,
                "messages": [SystemMessage(INVESTIGATOR + (TEAM if self.team else "")), HumanMessage(start)]}

    def investigate(self, state):
        """One turn of thinking. The AI always answers with a tool call: one of the tools, or its conclusion."""
        messages, last = state["messages"], self._tools_left(state) <= 0 or not self._can_afford(state)
        if last and not (isinstance(messages[-1], HumanMessage) and messages[-1].content == LAST_CALL):
            messages = [*messages, HumanMessage(LAST_CALL)]
        try:
            reply, cost = self.model.choose(messages, self._tools(), only=CONCLUDE if last else None)
        except Exception as error:
            self._must_stop(error)
            if len(state["log"]) < 3:
                raise  # nothing of its own yet, so there is nothing to save
            self.say(f"The AI could not be reached ({type(error).__name__}). The report is written from what was found")
            return {"conclusion": unfinished_conclusion()}
        messages, spent = [*messages, reply], state["spent"] + cost
        call = reply.tool_calls[0] if reply.tool_calls else {"name": "", "args": {}, "id": ""}
        if call["name"] != CONCLUDE:
            return {"messages": messages, "spent": spent}
        conclusion, missing = self._judge(state, call["args"])
        if not missing or last or state["refusals"] >= MOST_REFUSALS:
            self.say("\nThe investigator has a conclusion")
            return {"messages": messages, "spent": spent, "conclusion": conclusion}
        self.say("\nThe conclusion was sent back:\n" + missing)
        messages.append(ToolMessage(LOOK_FURTHER.format(missing=missing), tool_call_id=call["id"]))
        return {"messages": messages, "spent": spent, "refusals": state["refusals"] + 1}

    def use_tool(self, state):
        """Runs the tool that the AI asked for, and puts the answer into the conversation."""
        messages, log, evidence, spent = list(state["messages"]), list(state["log"]), list(state["evidence"]), state["spent"]
        reply = messages[-1]
        if not isinstance(reply, AIMessage):
            return {}  # a conclusion was sent back, so the AI goes first
        for call in reply.invalid_tool_calls:
            messages.append(ToolMessage("Your arguments were not valid JSON. Try again.", tool_call_id=call["id"]))
        if not reply.tool_calls and not reply.invalid_tool_calls:
            messages.append(HumanMessage("Answer with a tool call: one of the tools, or your conclusion."))
        if not reply.tool_calls:  # counts as a call, so that this can never go on for ever
            log.append(self._entry("none", {}, {"evidence": [], "status": "refused", "message": "The AI did not ask for a tool"}))
        for position, call in enumerate(reply.tool_calls):
            if position:  # one step at a time, so that each answer can decide the next one
                messages.append(ToolMessage("Not done. Use one tool at a time.", tool_call_id=call["id"]))
                continue
            thoughts = {k: str(call["args"].get(k, "")) for k in THOUGHTS}
            arguments = {k: v for k, v in call["args"].items() if k not in THOUGHTS and v is not None}
            self.say(f"\n[{thoughts['useful']}] {thoughts['learned']}\n  Theory: {thoughts['theory']}\n  {call['name']} {json.dumps(arguments)}")
            if self.team:
                text, entries, cost = self._specialist(call["name"], str(arguments.get("question", "")), thoughts, {**state, "log": log})
                log += entries
                spent += cost
                evidence = list(dict.fromkeys(evidence + [i for e in entries for i in e["evidence"]]))
                messages.append(ToolMessage(f"{text}\nYour team can use {max(0, self.gateway.max_steps - len(log))} more tool calls.", tool_call_id=call["id"]))
                continue
            answer = self._use(call["name"], arguments, INVESTIGATORS_TOOLS)
            entry = {**self._entry(call["name"], arguments, answer), **thoughts}
            log.append(entry)
            evidence = list(dict.fromkeys(evidence + entry["evidence"]))
            self.say(f"  -> {entry['outcome']}")
            text = "\n".join(filter(None, [answer["message"], self._evidence(entry["evidence"]) if entry["evidence"] else "",
                                           f"You can use {self.gateway.max_steps - len(log)} more tool calls."]))
            messages.append(ToolMessage(text, tool_call_id=call["id"]))
        return {"messages": messages, "log": log, "evidence": evidence, "spent": spent}

    def _specialist(self, name, question, thoughts, state):
        """One question for one specialist: a short conversation of its own. Returns (its answer as text, its tool calls, what it cost)."""
        who = SPECIALISTS.get(name)
        if not who or not question:
            missed = self._entry(name or "none", {}, {"evidence": [], "status": "refused", "message": "No such specialist, or no question"})
            return f"Ask one of {', '.join(SPECIALISTS)}, with a question.", [missed], 0.0
        entries, cost, known = [], 0.0, state["starter"][:1]  # E1 is the ticket
        context = self.gateway.context
        talk = [SystemMessage(SPECIALIST.format(**who)), HumanMessage(
            f"Ticket {context.ticket}. The time now is {context.as_of:%Y-%m-%d %H:%M} UTC.\n\nThe ticket:\n{self._evidence(known)}\n\n"
            f"{self._known_to_the_team(state)}The lead asks: {question}\nThe theory behind it: {thoughts['theory']}")]
        tools = [*self._with_thoughts(self.gateway.describe(who["tools"])),
                 {"name": REPORT_BACK, "description": SpecialistAnswer.__doc__, "parameters": SpecialistAnswer.model_json_schema()}]
        for turn in range(1, SPECIALIST_TURNS + 1):
            now = {**state, "log": [*state["log"], *entries], "spent": state["spent"] + cost}
            last = turn == SPECIALIST_TURNS or self._tools_left(now) <= 0 or not self._can_afford(now)
            try:
                reply, price = self.model.choose(talk, tools, only=REPORT_BACK if last else None)
            except Exception as error:
                self._must_stop(error)
                return f"The {who['title']} could not be reached. It found: {self._found(entries)}", entries, cost
            cost += price
            talk.append(reply)
            for call in reply.invalid_tool_calls:
                talk.append(ToolMessage("Your arguments were not valid JSON. Try again.", tool_call_id=call["id"]))
            if not reply.tool_calls:
                talk.append(HumanMessage("Answer with a tool call: one of your tools, or report_back."))
            for position, call in enumerate(reply.tool_calls):
                if position:
                    talk.append(ToolMessage("Not done. Use one tool at a time.", tool_call_id=call["id"]))
                elif call["name"] == REPORT_BACK:
                    try:
                        found = SpecialistAnswer.model_validate(call["args"])
                    except ValidationError as error:
                        talk.append(ToolMessage(f"Fill in every field. {error.errors()[0]['msg']}", tool_call_id=call["id"]))
                        continue
                    self.say(f"  {who['title']}: {found.answer}")
                    real = [i for i in found.evidence if any(i in e["evidence"] for e in entries)]
                    return "\n".join(filter(None, [
                        f"The {who['title']} answers: {found.answer}", f"Evidence: {', '.join(real)}" if real else "No evidence was found for this",
                        f"Also noticed: {found.also_noticed}" if found.also_noticed else "",
                        f"Could not find: {found.not_found}" if found.not_found else ""])), entries or [self._entry(name, {}, {
                            "evidence": [], "status": "refused", "message": "Answered without looking"})], cost
                else:
                    its = {k: str(call["args"].get(k, "")) for k in THOUGHTS}
                    arguments = {k: v for k, v in call["args"].items() if k not in THOUGHTS and v is not None}
                    answer = self._use(call["name"], arguments, who["tools"])
                    entries.append({**self._entry(call["name"], arguments, answer), **its})
                    self.say(f"  {who['title']} uses {call['name']} {json.dumps(arguments)} -> {entries[-1]['outcome']}")
                    talk.append(ToolMessage("\n".join(filter(None, [answer["message"], self._evidence(entries[-1]["evidence"]) if entries[-1]["evidence"] else ""])),
                                            tool_call_id=call["id"]))
        return f"The {who['title']} did not finish its answer. It found: {self._found(entries)}", entries or [self._entry(name, {}, {
            "evidence": [], "status": "refused", "message": "Did not answer"})], cost

    def _known_to_the_team(self, state):
        """What the others already looked up, so that nobody asks the same again."""
        asked = [f"- {e['tool']} {json.dumps(e['arguments'])}: {', '.join(e['evidence']) or e['outcome']}" for e in state["log"] if e["evidence"] and "theory" in e]
        chart = self._evidence([i for i in state["starter"][1:]])
        return "\n\n".join(filter(None, [f"The map of the service that is probably meant. It is already made, and it can be the wrong service:\n{chart}" if chart else "",
                                         "Your team already asked, so do not ask it again:\n" + "\n".join(asked[-15:]) if asked else ""])) + ("\n\n" if chart or asked else "")

    def _found(self, entries):
        ids = [i for e in entries for i in e["evidence"]]
        return "\n" + self._evidence(ids) if ids else "nothing"

    def write(self, state):
        self.say("Writing the report")
        try:
            draft, cost = self._draft(state)
        except Exception as error:
            self._must_stop(error)
            self.say(f"The writer could not be reached ({type(error).__name__}). Our own code writes a short report")
            return {"draft": plain_report(state["conclusion"], type(error).__name__)}
        return {"draft": draft.model_dump(), "spent": state["spent"] + cost}

    def _draft(self, state):
        return self.model.ask(WRITER, "\n\n".join(filter(None, [
            f"Ticket {self.gateway.context.ticket}. The time now is {self.gateway.context.as_of:%Y-%m-%d %H:%M} UTC.", self._previous(),
            self._evidence(state["evidence"]), self._story(state), "The investigator's conclusion:\n" + json.dumps(state["conclusion"], indent=1),
            "Write the report now, using only this evidence."])), Report)

    def check(self, state):
        self.say("Checking every claim against the evidence")
        draft = state["draft"]
        numbered = {**draft, "findings": [{"number": i, **f} for i, f in enumerate(draft["findings"], 1)],
                    "causes": [{"cause_number": i, **c} for i, c in enumerate(draft["causes"], 1)],
                    "timeline": [{"number": i, **m} for i, m in enumerate(draft["timeline"], 1)]}
        try:
            review, cost = self.checker.ask(
                CHECKER, f"Draft:\n{json.dumps(numbered, indent=1)}\n\n{self._evidence(state['evidence'])}", Review)
            review = review.model_dump()
        except Exception as error:
            self._must_stop(error)
            self.say(f"The checker could not be reached ({type(error).__name__}). Every cause gets a lower confidence")
            review, cost = {"summary": draft["summary"], "wrong_moments": [], "wrong_findings": [], "verdicts": [
                {"cause_number": n, "verdict": "overstated", "reason": "Nobody checked this cause: the checker could not be reached"}
                for n in range(1, len(draft["causes"]) + 1)]}, 0.0
        kinds = {f"E{r['number']}": r["kind"] for r in self._rows(state["evidence"])}
        report = apply_review(draft, review, kinds, state["starter"])
        spent = state["spent"] + cost
        report.update(evidence=state["evidence"], starter=state["starter"], questions=len(state["log"]), cost=round(spent, 6),
                      conclusion=state["conclusion"], kind=state["conclusion"].get("kind", "incident"), models=[self.model.name, self.checker.name])
        return {"report": report, "spent": spent}

    def _must_stop(self, error):
        """A run that is saved in a database can carry on later, so it stops here. Any other run goes on, and reports what it has."""
        if isinstance(error, Stopped) or self.store.lasts:
            raise error

    # ------------------------------------------------ May it stop?

    def _judge(self, state, arguments):
        """Reads a conclusion and says what is still missing. The map alone is never enough."""
        try:
            conclusion = Conclusion.model_validate(arguments).model_dump()
        except ValidationError as error:
            return arguments, "\n".join(f"- {'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()[:6])
        if conclusion["kind"] == "request or other":
            return conclusion, ""
        real, own = set(state["evidence"]), [e for e in state["log"] if "theory" in e and e["status"] in ("ok", "failed")]
        if conclusion["kind"] == "software bug":  # servers and timing say little about a bug, but the code must be read
            looked = any(e["tool"] in ("read_file", "read_change", "search_changes") for e in own)
            return conclusion, "" if looked else "- You call it a software bug, but have not looked at any code or change yourself"
        missing = []  # a system that did not answer counts as looked at, because asking again will not help
        if len(own) < OWN_ANSWERS:
            missing.append(f"You have {len(own)} answers of your own, besides the map. Look at least {OWN_ANSWERS} times")
        for tools, area in ((METRICS, "the metrics"), (CHANGES, "deployments and code changes")):
            if not any(e["tool"] in tools for e in own):
                missing.append(f"You have not looked at {area} yourself")
        for name in QUESTIONS:
            answer = conclusion[name]
            if not answer["could_not_check"] and not real & set(answer["evidence"]):
                missing.append(f"'{name}' has no evidence, and does not say why it cannot be checked")
        found = {i for e in own for i in e["evidence"]} - set(state["starter"])
        if not conclusion["mechanism"]["could_not_check"] and not found & set(conclusion["mechanism"]["evidence"]):
            missing.append("'mechanism' only rests on the map. Test it yourself, or say why that is not possible")
        if not any(t["evidence_against"] or t["status"] in ("unlikely", "ruled out") for t in conclusion["theories"]):
            missing.append("No theory was put to the test. Say what speaks against each one, and check it")
        return conclusion, "\n".join(f"- {m}" for m in missing)

    # ------------------------------------------------ Helpers

    def _tools(self):
        """The tools in the form that AI models understand, each with the fields that make it think first."""
        if self.team:
            tools = [{"name": name, "description": who["asks"], "parameters": {"type": "object", "properties": {
                "question": {"type": "string", "description": "One precise question: service, site, period, and what you want to know"}}, "required": ["question"]}}
                for name, who in SPECIALISTS.items()]
        else:
            tools = self.gateway.describe(INVESTIGATORS_TOOLS)
        return [*self._with_thoughts(tools), {"name": CONCLUDE, "description": Conclusion.__doc__, "parameters": Conclusion.model_json_schema()}]

    @staticmethod
    def _with_thoughts(tools):
        for tool in tools:
            form = tool["parameters"]
            form["properties"] = {**THOUGHTS, **form.get("properties", {})}
            form["required"] = [*THOUGHTS, *form.get("required", [])]
        return tools

    def _use(self, tool, arguments, allowed=None):
        # The AI can ask for a tool that does not exist. Those share one name in the trace.
        name = tool if tool in self.gateway.tools else "unknown-tool"
        return tracing.tool(name, arguments, lambda: self.gateway.call(tool, arguments, allowed))

    def _can_afford(self, state):
        # Keep a third of the money for writing and checking.
        return state["spent"] < self.max_cost * 2 / 3

    def _tools_left(self, state):
        return self.gateway.max_steps - len(state["log"])

    def _entry(self, tool, arguments, answer):
        ids = [e["id"] for e in answer["evidence"]]
        quality = {e["quality"] for e in answer["evidence"]}
        outcome = answer["message"] or f"{', '.join(ids)} ({'/'.join(sorted(quality))})"
        return {"tool": tool, "arguments": arguments, "status": answer["status"], "outcome": outcome, "evidence": ids}

    def _rows(self, ids):
        rows = self.store.evidence(self.gateway.version["case_id"], [int(i[1:]) for i in ids])
        return sorted(rows, key=lambda r: ids.index(f"E{r['number']}"))

    def _previous(self):
        if not self.previous:
            return ""
        old = {k: self.previous[k] for k in ("summary", "causes", "could_not_check")}
        return ("This is a re-check. Your previous report is below. New evidence may change it. Evidence up to "
                f"{self.previous['evidence'][-1]} was already known then.\n{json.dumps(old)}")

    def _evidence(self, ids):
        parts = []
        for row in self._rows(ids):
            # Public text could contain our own marker, so take it out.
            text = row["summary"].replace("<evidence", "<_evidence").replace("</evidence", "</_evidence")
            when = f' at="{row["happened_at"].astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC"' if row["happened_at"] else ""
            parts.append(f'<evidence id="E{row["number"]}" source="{row["source"]}" kind="{row["kind"]}" '
                         f'quality="{row["quality"]}"{when}>\n{text}\n</evidence>')
        return "\n".join(parts)

    def _story(self, state):
        lines = [f"{n}. {e['learned']} (useful: {e['useful']})\n   Theory: {e['theory']}\n   Checked with {e['tool']} {json.dumps(e['arguments'])}: "
                 f"{e['outcome']}" for n, e in enumerate((e for e in state["log"] if "theory" in e), 1)]
        return "How the investigation went:\n" + "\n".join(lines) if lines else ""


LOWER = {"high": "medium", "medium": "low", "low": "low"}


def apply_review(draft, review, kinds, starter=()):
    """The reviewer gives opinions. This code applies them. Only a cause that the evidence contradicts is removed. An idea that is
    not proven stays, with low confidence and the reason, because it may be the clue that the engineer needs."""
    verdicts = {v["cause_number"]: v for v in review["verdicts"]}
    kept, removed = [], []
    for number, cause in enumerate(draft["causes"][:3], 1):
        real = [i for i in cause["evidence"] if i in kinds]
        verdict = verdicts.get(number, {"verdict": "overstated", "reason": "The reviewer did not assess this cause"})
        if not real or verdict["verdict"] == "contradicted":
            removed.append({"cause": cause["cause"], "reason": verdict["reason"] if real else "No real evidence was cited"})
            continue
        confidence, note = cause["confidence"], ""
        if verdict["verdict"] == "overstated":
            confidence, note = LOWER[confidence], verdict["reason"]
        if verdict["verdict"] == "unproven":
            confidence, note = "low", f"Possible, not proven. {verdict['reason']}"
        if confidence == "high" and all(kinds[i] == "claimed" for i in real):
            confidence, note = "medium", "Rests only on what people said"
        if confidence != "low" and starter and set(real) <= set(starter):
            confidence, note = "low", "Rests only on the ticket and the map. The investigator found no proof of its own"
        kept.append({**cause, "evidence": real, "confidence": confidence, "reviewer_note": note})
    kept.sort(key=lambda c: ("high", "medium", "low").index(c["confidence"]))
    timeline = [{**m, "evidence": [i for i in m["evidence"] if i in kinds]} for n, m in enumerate(draft["timeline"], 1)
                if n not in review["wrong_moments"] and any(i in kinds for i in m["evidence"])]
    findings = [{**f, "evidence": [i for i in f["evidence"] if i in kinds]} for n, f in enumerate(draft["findings"], 1)
                if n not in review["wrong_findings"] and any(i in kinds for i in f["evidence"])]
    return {**draft, "summary": review["summary"], "findings": findings, "causes": kept, "removed": removed, "timeline": timeline}


def investigate(store, http, ticket, as_of, token, model, checker, max_steps=20, max_cost=0.05, say=print, comments=False, service=None, team=False):
    """Investigates one ticket up to one moment. Returns (version, report).

    If the same run stopped part-way, it carries on. If there is an earlier report, this is a
    re-check that builds on it. A run at the same moment starts fresh, so tests stay fair.
    """
    case = store.case(ticket)

    def agent_for(version):
        gateway = Gateway(store, http, ticket, version, token, max_steps, comments=comments)
        return Agent(store, gateway, model, checker, store.report_before(case["id"], as_of), max_cost, say, service, team)

    version, agent = store.running(case["id"]), None
    if version and version["as_of"] == as_of:
        agent = agent_for(version)
    resumed = bool(agent and agent.unfinished())
    if resumed:
        say(f"Carrying on with version {version['number']}")
    else:
        if version:
            store.finish_version(version["id"], "failed")
        version = store.start_version(case["id"], as_of)
        agent = agent_for(version)
    with tracing.run(ticket, version["number"], as_of, recheck=bool(agent.previous), resumed=resumed) as trace:
        report = agent.run()
        trace.update(output={k: report[k] for k in ("summary", "causes", "removed", "could_not_check", "next_steps")},
                     metadata={"questions": report["questions"], "cost_usd": report["cost"]})
    store.finish_version(version["id"], "finished", report)
    return version, report
