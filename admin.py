"""The admin app: start a run, watch it, stop it, and look inside it.   streamlit run admin.py

This file only draws screens. Everything it shows comes from investigator/watch.py.
"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values, load_dotenv

from investigator import tracing, watch
from investigator.__main__ import time_limit
from investigator.model import CHEAPEST

ALL, SNAPSHOT, EXAM = "All runs", "Snapshot", "Exam"
ENV = Path(__file__).parent / ".env"
load_dotenv(ENV)
st.set_page_config(page_title="Incident investigator", page_icon=":material/search:", layout="wide")


@st.cache_resource
def connect_tracing():
    tracing.start()


def dollars(value):
    return f"\\${value:.4f}"  # a plain $ would start a formula in Streamlit


@st.cache_data(show_spinner="Reading when the ticket was opened")
def opened_at(ticket):
    return watch.opened_at(ticket)


def moment_of(ticket, text):
    """The time that a run pretends it is. Empty means: when the ticket was opened."""
    text = text.strip()
    moment = time_limit(text) if text else opened_at(ticket)
    if moment > datetime.now(timezone.utc).replace(second=59):
        raise ValueError("that time is in the future")
    return moment


WHEN = {"placeholder": "Empty: when the ticket was opened",
        "help": "The agent sees nothing after this time, so it cannot read the fix that came later. Write now for a live ticket."}


TEAM_HELP = ("The team has a lead and three specialists: Grafana, Gerrit and deployments. It makes more AI calls, so it costs more. "
             "Compare both on the same ticket before you decide which one is better.")


def openai_key():
    """The key from .env, or one that you type in for now. A typed key is kept in memory only, and is gone when you close or reload the page."""
    saved = dotenv_values(ENV).get("OPENAI_API_KEY")  # read again, so that a change needs no restart
    if saved:
        st.caption("Uses the OpenAI key in .env. Delete it there to type it in here instead.")
        return saved
    os.environ.pop("OPENAI_API_KEY", None)
    return st.text_input("Your OpenAI key", type="password", key="typed_key", help="Only kept in memory, never written to a file. If the browser offers to remember it, say no.").strip()


def budget_note():
    names = {os.environ.get(k, CHEAPEST).split(":")[-1] for k in ("AI_MODEL", "AI_CHECKER")}
    st.caption(f"Model: {' and '.join(sorted(names))}, {os.environ.get('AI_TIER', 'flex')} tier. Used so far: {dollars(watch.spent(watch.all_runs(archived=True)))} "
               f"of the \\${watch.total_limit():.2f} you allow for all runs together")


# ---------------------------------------------------------------- Left side: start and stop

def left_side():
    with st.sidebar:
        st.title("Incident investigator")
        st.radio("Show", [SNAPSHOT, "One run", EXAM, ALL], key="page", help="Snapshot: only the facts, no AI, free. Exam: several tickets, one after another.")
        if st.session_state.page in (SNAPSHOT, EXAM):
            return None
        run = watch.current
        busy = bool(run and run.status == "running")
        if busy:
            st.write(f"**{run.ticket}** is running.")
            if st.button("Stop this run", type="primary", icon=":material/stop_circle:", disabled=run.stop_asked, width="stretch"):
                run.stop()
                st.rerun()
            st.caption("Stopping. The step in progress finishes first, then nothing more starts." if run.stop_asked else
                       "Stop prevents every further AI call. A call that is already on its way still finishes and is charged.")
        else:
            new_run()
        saved = sorted(watch.RUNS.glob("*.json"), reverse=True)
        if saved and not busy and st.session_state.get("page") != ALL:
            st.divider()
            chosen = st.selectbox("Or open an earlier run (free)", saved, index=None, format_func=lambda f: f.stem, key="opened")
            if chosen:
                try:
                    return watch.Run.load(chosen)
                except (ValueError, KeyError, AttributeError):
                    st.error("That file could not be read.")
        return watch.current


def forget_opened():
    st.session_state.opened = None


def new_run():
    ticket = st.text_input("Ticket", "T427839").strip().upper()
    moment = st.text_input("Pretend it is (UTC)", **WHEN)
    paid = st.radio("Who thinks?", ["A script, free", "GPT, paid"], help="The script uses every tool once on the real systems. Use it to check that everything works.") == "GPT, paid"
    max_steps = st.slider("Most tool calls allowed", 5, 30, 20, help="Each question to a website system counts as one.")
    max_cost, approved, ready, purpose, key, team = 0.05, False, True, "", None, False
    if paid:
        max_cost = st.slider("Most money allowed", 0.01, 0.10, 0.05, 0.01, format="$%.2f")
        key, runs = openai_key(), watch.all_runs()
        budget_note()
        try:
            twin = watch.same_run(runs, ticket, moment_of(ticket, moment), os.environ.get("AI_MODEL", CHEAPEST), watch.code_version())
        except Exception:  # a wrong time or ticket. Start says what is wrong
            twin = None
        if twin:
            st.warning(f"You already paid for this exact run: {twin.file.stem}. Nothing in the code has changed since. Open it below for free.")
        team = st.radio("Who investigates?", ["One investigator", "Team of specialists"], help=TEAM_HELP) == "Team of specialists"
        purpose = st.text_input("What do you want to learn from this run?", key=f"why{st.session_state.get('runs', 0)}", placeholder="Does Luna check memory?").strip()
        # The key holds a counter, so the box is empty again after every run.
        approved = st.checkbox(f"I agree to spend up to about \\${max_cost:.2f}", key=f"agree{st.session_state.get('runs', 0)}")
        ready = bool(key and approved and purpose)
    keep = st.toggle("Save in Neon", help="On: an unfinished run of the same ticket and time is continued. Off: always starts from zero, and nothing goes to your database. Either way, the run is kept as a file in data/runs.")
    if st.button("Start", type="primary", icon=":material/play_arrow:", disabled=not (ready and ticket), width="stretch", on_click=forget_opened):
        try:
            watch.start(ticket, moment_of(ticket, moment), paid, approved, keep, max_steps, max_cost, purpose=purpose, key=key, team=team)
        except Exception as problem:
            st.error(tracing.hide(f"Could not start: {problem}")[:600])
        else:
            st.session_state.runs = st.session_state.get("runs", 0) + 1
            st.rerun()


# ---------------------------------------------------------------- Top: where are we now?

STEPS = {"ticket": "Map\n(our code, no AI)", "investigate": "Investigator\nthinks", "tool": "Tool\nfetches facts",
         "write": "Writer", "check": "Checker", "done": "Done"}
USEFUL = {"yes": "✅ Useful", "no": "➖ Not useful", "unclear": "⚠️ Unclear"}
QUESTION_NAMES = {"health": "What is wrong, and where?", "start": "Since when?", "changes": "What changed before that?",
                  "mechanism": "How could that cause it?", "alternatives": "What else could it be?"}
THEORY_MARKS = {"likely": "🟢", "possible": "🟡", "unlikely": "🟠", "ruled out": "🔴"}


def picture(run):
    def box(name):
        here = name == run.stage and run.status in ("running", "finished")
        return f'{name} [label="{STEPS[name]}", fillcolor="{"#ff4b4b" if here else "#ffffff"}", fontcolor="{"#ffffff" if here else "#222222"}"]'
    st.graphviz_chart(f"""digraph {{ rankdir=LR; bgcolor=transparent; nodesep=0.3; ranksep=0.35
        node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=12, color="#888888", margin="0.15,0.1"]; edge [color="#888888", fontname=Helvetica, fontsize=11, fontcolor="#888888"]
        {'; '.join(box(n) for n in STEPS)}
        ticket -> investigate; investigate -> tool [label="asks"]; tool -> investigate [label="answers"]; investigate -> write; write -> check; check -> done }}""", width="stretch")


def top(run):
    sums, seconds = watch.totals(run.events), (run.ended or time.time()) - run.started
    st.subheader(f"{run.ticket}: {run.status}" + ("" if run.paid else " (rehearsal, no AI)"))
    picture(run)
    if run.status == "running" and run.waiting_since:
        st.info(f"Waiting for the AI: {time.time() - run.waiting_since:.0f} s. The cheap flex tier can take minutes." if run.paid else "Script is answering")
    if watch.carried_on(run):
        st.warning("This run did not start from zero. It picked up an unfinished run of the same ticket and time in Neon, so the earlier "
                   "questions and their cost are not shown here. To start from zero, switch Save in Neon off.")
    if run.error:
        (st.error if run.status == "failed" else st.warning)(run.error)
    cells = st.columns(6)
    cells[0].metric("Tool calls", f"{sums['questions']} of {run.max_steps}", help="At the limit, the team must write its report. That is why the loop cannot be endless.")
    cells[1].metric("AI calls", sums["calls"])
    cells[2].metric("Tokens sent", f"{sums['in']:,}")
    cells[3].metric("Tokens written", f"{sums['out']:,}")
    cells[4].metric("Spent", dollars(sums["cost"]), help=f"Limit {dollars(run.max_cost)}. New questions stop at two thirds of it, so there is money left for the report.")
    cells[5].metric("Time", f"{int(seconds) // 60}:{int(seconds) % 60:02d}")
    if run.paid:
        st.progress(min(1.0, sums["cost"] / run.max_cost), f"{dollars(sums['cost'])} of {dollars(run.max_cost)}")


# ---------------------------------------------------------------- The tabs

def show_evidence(items):
    for item in items:
        st.markdown(f"**{item['id']}** from {item['source']}: " + ("said by a person" if item["claimed"] else "measured by a system") + f", {item['quality']}")
        st.code(item["text"], language=None, wrap_lines=True)


def turns(run):
    return [lap for lap in watch.laps(run.events) if lap["ai"] and lap["ai"]["purpose"] == "Turn" and lap["ai"]["answer"]]


def trail_tab(run):
    st.write("How the investigator got from one clue to the next. It starts from the map, but it has to find its own proof.")
    shown = turns(run)
    if not shown:
        st.write("Nothing yet." if run.status == "running" else "This run is from before there was one investigator. See the Steps tab.")
    for number, lap in enumerate(shown, 1):
        asked, question = lap["ai"]["answer"]["arguments"], lap["question"]
        with st.container(border=True):
            if lap["ai"]["answer"]["tool"] == "conclude":
                later = number < len(shown)
                st.markdown(f"**{number}. {'It wanted to stop, but our code sent it back' if later else 'It has a conclusion'}**")
                if not later:
                    st.write("See the Answers tab.")
                continue
            if lap["ai"]["answer"]["tool"] == "report_back":
                st.markdown(f"**{number}. A specialist reports back to the lead**")
                st.text("\n".join(filter(None, (asked.get("answer"), asked.get("also_noticed"), asked.get("not_found")))))
                continue
            st.markdown(f"**{number}. {USEFUL.get(asked.get('useful'), '')}: what it learned from the step before**")
            st.text(asked.get("learned", ""))
            st.markdown("**The theory it tests now**")
            st.text(asked.get("theory", ""))
            st.caption(f"Expects: {asked.get('expect', '')}")
            if asked.get("question"):  # the lead of a team
                st.code(f"{lap['ai']['answer']['tool']}: {asked['question']}", language=None, wrap_lines=True)
            if question:
                st.code(f"{question['tool']} {json.dumps(question['arguments'])}", language=None, wrap_lines=True)
                result = ", ".join(question["evidence"]) or question["message"]
                (st.success if question["status"] == "ok" else st.warning)(f"{question['status']}: {result}")
                if lap["evidence"]:
                    with st.expander(f"Read {', '.join(e['id'] for e in lap['evidence'])}"):
                        show_evidence(lap["evidence"])


def answers_tab(run):
    done = [lap["ai"]["answer"]["arguments"] for lap in turns(run) if lap["ai"]["answer"]["tool"] == "conclude"]
    if not done or not isinstance(done[-1].get("health"), dict):
        st.write("The investigator has not concluded yet.")
        return
    for name, question in QUESTION_NAMES.items():
        answer = done[-1].get(name) or {}
        with st.container(border=True):
            st.markdown(f"**{question}**")
            st.text(answer.get("answer", ""))
            if answer.get("could_not_check"):
                st.warning(f"Could not check: {answer['could_not_check']}")
            st.caption(f"Evidence: {', '.join(answer.get('evidence') or []) or 'none'}")
    st.markdown("#### Theories it tested")
    for t in done[-1].get("theories") or []:
        st.text(f"{THEORY_MARKS.get(t['status'], '')} {t['status']}: {t['theory']}\n   for: {', '.join(t['evidence_for']) or '-'}   against: {', '.join(t['evidence_against']) or '-'}")


def map_tab(run):
    found = [e for e in run.events if e["kind"] == "evidence" and e["source"] in ("ticket", "vital signs", "timeline", "alarms")]
    st.write("What the investigator was given at the start. Our code made it, without AI. It only helps to choose a direction.")
    show_evidence(found[:4])


def show_step(ai):
    """What one AI call decided, in any design."""
    answer = ai["answer"]
    if ai["purpose"] == "Turn":
        st.text(answer["arguments"].get("learned") or "")
        st.code(answer["tool"], language=None)
    else:
        st.json(answer, expanded=1)


def steps_tab(run):
    for number, lap in enumerate(watch.laps(run.events)):
        ai, question = lap["ai"], lap["question"]
        if number == 0 and watch.carried_on(run):
            continue
        with st.container(border=True):
            if ai is None:
                st.markdown("#### Start: read the ticket")
            else:
                st.markdown(f"#### AI call {number}: {watch.PURPOSE[ai['purpose']].lower()}")
                if ai["error"]:
                    st.error(ai["error"])
                    continue
                if ai["purpose"] in ("Turn", "Plan", "Decision", "Step"):
                    show_step(ai)
                elif ai["purpose"] == "NextMove":
                    move = ai["answer"]
                    st.markdown("**What it was thinking**")
                    st.text(move["reason"])
                    if move["action"] == "ask":
                        st.markdown("**What it asked for**")
                        st.code(f"{move['tool']} {move['arguments_json']}", language=None, wrap_lines=True)
                    else:
                        st.markdown("It has enough, and wants to write the report.")
                    if move["causes"]:
                        with st.expander(f"Its {len(move['causes'])} possible causes at this point"):
                            st.dataframe([{"Cause": c["cause"], "Status": c["status"], "For": ", ".join(c["evidence_for"]),
                                           "Against": ", ".join(c["evidence_against"])} for c in move["causes"]], hide_index=True)
                else:
                    st.write("Finished. See the Report tab.")
                st.caption(f"{ai['tokens'].get('in', 0):,} tokens sent, {ai['tokens'].get('out', 0):,} written, {dollars(ai['cost'])}, {ai['seconds']} s")
            if question:
                raw, kept = sum(w["size"] for w in lap["web"]), sum(len(e["text"]) for e in lap["evidence"])
                if question["status"] == "ok":
                    ids = ", ".join(question["evidence"])
                    where = f"{raw:,} characters fetched" if lap["web"] else "answered without a new web request"
                    st.success(f"The guard let it through. {where}, {kept:,} kept as {ids}.")
                else:
                    st.warning(f"{question['status'].capitalize()}: {question['message']}")
                if lap["evidence"]:
                    with st.expander(f"What we kept: {', '.join(e['id'] for e in lap['evidence'])}"):
                        show_evidence(lap["evidence"])
            elif lap["web"]:
                st.write(f"Fetching: {len(lap['web'])} web requests so far")


def cleaning_tab(run):
    st.write("Left: what the website sent. Right: what our code kept and shows to the AI. Everything the right side leaves out is money saved.")
    st.caption("For an old ticket, the left side can give away how it ended. Our code removes everything after the time limit, so the AI never sees that.")
    for number, lap in enumerate(watch.laps(run.events)):
        if not lap["question"]:
            continue
        raw, kept = sum(w["size"] for w in lap["web"]), sum(len(e["text"]) for e in lap["evidence"])
        with st.expander(f"{lap['question']['tool']}: {raw:,} characters became {kept:,}" if lap["web"] else
                         f"{lap['question']['tool']}: raw replies not recorded, or answered from the cache", expanded=number == 0):
            left, right = st.columns(2)
            with left:
                for web in lap["web"]:
                    st.caption(f"{web['url']}  ·  {web['size']:,} characters, {web['seconds']} s")
                    st.code(web["preview"] + ("\n[only the start is shown]" if web["size"] > len(web["preview"]) else ""), language=None, wrap_lines=True, height=300)
            with right:
                show_evidence(lap["evidence"])


def prompts_tab(run):
    calls = [e for e in run.events if e["kind"] == "ai"]
    if not calls:
        st.write("No AI call yet.")
        return
    chosen = st.selectbox("AI call", range(len(calls)), key="call", format_func=lambda i: f"{i + 1}. {watch.PURPOSE[calls[i]['purpose']]}")
    call = calls[min(chosen or 0, len(calls) - 1)]
    if not run.paid:
        st.info("This is a rehearsal. The prompt is real, but it went to a script instead of GPT.")
    parts = watch.prompt_parts(call["rules"], call["prompt"], call["form"].get("tools") or ())
    size = sum(n for _, n in parts)
    st.markdown("**What fills this prompt**")
    st.dataframe([{"Part": name, "Share": 100 * n / size, "Characters": n, "Tokens, about": round((call["tokens"].get("in") or size / 3.3) * n / size)}
                  for name, n in parts], hide_index=True,
                 column_config={"Share": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)})
    left, right = st.columns(2)
    with left:
        st.markdown("**1. The rules** (system message, the same every time)")
        st.code(call["rules"], language=None, wrap_lines=True, height=260)
        st.markdown("**2. The case so far** (the conversation, grows every step)")
        text, place = call["prompt"], calls.index(call)
        if place and st.toggle("Show only what is new since the call before", key="new"):
            before = set(calls[place - 1]["prompt"].split("\n"))
            text = "\n".join(line for line in text.split("\n") if line not in before)
        st.code(text, language=None, wrap_lines=True, height=520)
    with right:
        st.markdown("**3. The tools it can use**" if call["purpose"] == "Turn" else "**3. The form it must fill in**")
        st.json(call["form"], expanded=1)
        st.markdown("**4. What came back**")
        st.json(call["answer"] or {"error": call["error"]}, expanded=2)


def cost_tab(run):
    calls = [e for e in run.events if e["kind"] == "ai"]
    if not any(c["tokens"] for c in calls):
        st.write("No tokens were used." if calls else "No AI call yet.")
        return
    st.markdown("**Tokens sent, by AI call.** New text costs full price. Reused text is much cheaper.")
    st.bar_chart([{"AI call": i, "New": c["tokens"].get("in", 0) - c["tokens"].get("reused", 0), "Reused": c["tokens"].get("reused", 0)}
                  for i, c in enumerate(calls, 1)], x="AI call", y=["New", "Reused"], y_label="Tokens")
    st.dataframe([{"AI call": i, "Purpose": watch.PURPOSE[c["purpose"]], "Model": c["model"], "Sent": c["tokens"].get("in", 0),
                   "Of which reused": c["tokens"].get("reused", 0), "Written": c["tokens"].get("out", 0),
                   "Of which thinking": c["tokens"].get("thinking", 0), "Cost": c["cost"], "Seconds": c["seconds"]}
                  for i, c in enumerate(calls, 1)], hide_index=True, column_config={"Cost": st.column_config.NumberColumn(format="$%.5f")})
    st.caption("The cost is our own calculation from OpenAI's prices. Your OpenAI usage page has the final word.")


def report_tab(run):
    report = run.report
    if not report:
        st.write("No report yet." if run.status == "running" else "This run ended without a report.")
        return
    if report.get("kind", "incident") != "incident":
        st.info(f"The investigator says that this is no incident, but a {report['kind']}: {(report.get('conclusion') or {}).get('kind_reason', '')}")
    st.text(report["summary"])
    findings = report.get("findings", [])  # older reports have none
    if findings:
        st.markdown("#### What we know")
        st.dataframe([{"About": f["about"], "Fact": f["fact"], "Evidence": ", ".join(f["evidence"])} for f in findings], hide_index=True,
                     column_config={"Fact": st.column_config.TextColumn(width="large")})
    st.markdown("#### Possible causes")
    if not report["causes"]:
        st.write("The cause cannot be told from the data we can reach. The facts above and the next steps are where to start.")
    for cause in report["causes"]:
        with st.container(border=True):
            st.markdown(f"**{cause['confidence'].capitalize()} confidence**, from {', '.join(cause['evidence'])}")
            st.text(cause["cause"] + "\n\n" + cause["explanation"])
            if cause["reviewer_note"]:
                st.caption(f"Lowered by the check: {cause['reviewer_note']}")
    for title, lines in (("Timeline", [f"{m['when']}  {m['what']} ({', '.join(m['evidence'])})" for m in report["timeline"]]),
                         ("Could not check", report["could_not_check"]), ("Next steps for the engineer", report["next_steps"]),
                         ("Removed by the check", [f"{r['cause']} ({r['reason']})" for r in report["removed"]])):
        if lines:
            st.markdown(f"#### {title}")
            st.text("\n".join(f"- {line}" for line in lines))


def notes_tab(run):
    if run.purpose:
        st.markdown("**Why you ran it**")
        st.text(run.purpose)
    if run.status == "running":
        st.write("You can write notes when the run has ended.")
        return
    text = st.text_area("What did you learn?", run.learned, key=f"note{run.started}", placeholder="It checked memory, but never opened change 1289978.")
    if st.button("Save note", key=f"save{run.started}"):
        run.learned = text.strip()
        run.save()
        st.success("Saved. It also shows in the list of all runs.")


def website_choice():
    """Nothing goes online by itself. Here you choose which runs everyone may see. Free, no AI."""
    st.subheader("Website")
    if not os.environ.get("DATABASE_URL"):
        st.write("The website needs DATABASE_URL in .env.")
        return
    ready = {f"{r.ticket}, {datetime.fromtimestamp(r.started):%d %b %H:%M}, {watch.outline(r)['Model']}": r
             for r in watch.all_runs(archived=True) if r.paid and r.report}
    chosen = st.multiselect("Show these runs on the website", ready, help="The report, the steps and the evidence. No prompts, no keys.")
    if st.button("Put on the website", disabled=not chosen):
        try:
            with watch.database() as store:
                for name in chosen:
                    store.publish(watch.for_website(ready[name]))
            st.success(f"{len(chosen)} on the website now. It can take a minute before you see them.")
        except Exception as problem:
            st.error(tracing.hide(f"{type(problem).__name__}: {problem}")[:400])
    if st.toggle("Show what is online now"):
        with watch.database() as store:
            online = {f"{v['ticket']}, {v['title'][:60]}, {v['model_name']}": v["id"] for v in store.published()}
            gone = st.multiselect("Take these off the website", online)
            if st.button("Take off", disabled=not gone):
                for name in gone:
                    store.unpublish(online[name])
                st.rerun()


def all_page():
    st.header("All runs")
    runs = watch.all_runs()
    if not runs:
        st.write("No runs yet.")
        return
    credit, used = float(os.environ.get("CREDIT", 25)), watch.spent(watch.all_runs(archived=True))
    paid = [r for r in runs if r.paid]
    cells = st.columns(4)
    cells[0].metric("Spent in all runs", dollars(used))
    cells[1].metric(f"Left of \\${credit:.0f}", f"\\${credit - used:.2f}", help="Only counts runs recorded here. Your OpenAI usage page has the final word.")
    cells[2].metric("Paid runs", len(paid))
    cells[3].metric("Free runs", len(runs) - len(paid))
    only = st.toggle("Only paid runs", True)
    st.dataframe([watch.outline(r) for r in (paid if only else runs)], hide_index=True, column_config={
        "When": st.column_config.DatetimeColumn(format="D MMM, HH:mm"), "Cost": st.column_config.NumberColumn(format="$%.4f"),
        "Result": st.column_config.TextColumn(width="medium"), "Why I ran it": st.column_config.TextColumn(width="medium"),
        "What I learned": st.column_config.TextColumn(width="medium"),
        "Code": st.column_config.TextColumn(help="Runs with the same letters used the same code, so they can be compared fairly.")})
    st.caption("To look inside a run, choose One run on the left and open it. That is free.")
    website_choice()


# ---------------------------------------------------------------- The exam

def exam_progress():
    run = watch.current
    if not watch.queue:
        st.rerun()  # it just ended, so show the results
    st.info(f"Running {watch.queue[0]}. After this one, {len(watch.queue) - 1} to go. You can leave this page open, or close it.")
    if run and run.status == "running":
        sums = watch.totals(run.events)
        st.write(f"{run.ticket}: {sums['questions']} tool calls, {dollars(sums['cost'])}, {time.time() - run.started:.0f} s")
        if st.button("Stop the exam", type="primary", icon=":material/stop_circle:", disabled=run.stop_asked):
            watch.queue[1:] = []
            run.stop()


def check_data(tickets):
    """Free, no AI: does our code find the right service, and does Wikimedia still have the measurements?"""
    rows, bar = [], st.progress(0.0)
    for number, ticket in enumerate(tickets):
        bar.progress(number / len(tickets), f"Checking {ticket}, {number + 1} of {len(tickets)}. About a minute each")
        try:
            shot = watch.snapshot(ticket, opened_at(ticket))
            signs = shot["evidence"][0]["data"]["signs"] if shot["evidence"] else []
            rows.append({"Ticket": ticket, "Our code looked at": shot["service"] or "found nothing", "Measurements found": len(signs), "Problem": ""})
        except Exception as problem:
            rows.append({"Ticket": ticket, "Our code looked at": "", "Measurements found": 0, "Problem": tracing.hide(f"{type(problem).__name__}: {problem}")[:200]})
    bar.empty()
    st.session_state.checked = rows


def exam_page():
    st.header("Exam")
    st.write("Several real tickets, one after another. Each one is run as if it was just opened, so no answer can leak in. "
             "Improve the agent with the practice tickets only. The unseen ones are for scoring.")
    tickets = watch.exam_tickets()
    if not tickets:
        st.warning("exam.json is missing.")
        return
    if watch.queue:
        st.fragment(exam_progress, run_every=2)()
        return
    for ticket, reason in watch.skipped.items():
        st.error(f"{ticket} could not start: {reason}")
    runs = [r for r in watch.all_runs() if r.paid]
    rows = []
    for item in tickets:
        last = next((r for r in runs if r.ticket == item["ticket"]), None)
        report = last.report if last and last.report else {}
        rows.append({"Ticket": item["ticket"], "Group": item["group"], "Problem": item["problem"], "Last paid run": last.status if last else "not yet",
                     "First cause": report["causes"][0]["cause"] if report.get("causes") else "", "Code": last.version if last else "",
                     "Cost": watch.totals(last.events)["cost"] if last else None})
    st.dataframe(rows, hide_index=True, column_config={"Cost": st.column_config.NumberColumn(format="$%.4f"),
                 "First cause": st.column_config.TextColumn(width="large")})
    group = st.radio("Which tickets?", ["unseen", "practice", "all"], horizontal=True)
    chosen = [t["ticket"] for t in tickets if group in (t["group"], "all")]
    free, paid = st.columns(2)
    with free, st.container(border=True):
        st.markdown("**1. Check the data, free**")
        st.write("No AI. Shows whether our code finds the right service and whether Wikimedia still has the measurements.")
        if st.button(f"Check {len(chosen)} tickets", width="stretch"):
            check_data(chosen)
        if st.session_state.get("checked"):
            st.dataframe(st.session_state.checked, hide_index=True)
    with paid, st.container(border=True):
        st.markdown("**2. Run them with GPT, paid**")
        key = openai_key()
        budget_note()
        st.write(f"Expect about \\${0.01 * len(chosen):.2f} and {4 * len(chosen)} minutes. Nothing goes to Neon.")
        count = st.session_state.get("exams", 0)  # the box is empty again after every exam
        team = st.radio("Who investigates?", ["One investigator", "Team of specialists"], horizontal=True, key="exam_team", help=TEAM_HELP) == "Team of specialists"
        agreed = st.checkbox(f"I agree to spend up to about \\${0.05 * len(chosen):.2f}", key=f"exam{count}-{group}")
        if st.button(f"Run {len(chosen)} tickets", type="primary", disabled=not (key and agreed), width="stretch"):
            try:
                watch.start_exam(chosen, paid=True, approved=agreed, purpose=f"Exam, {group} tickets{', team' if team else ''}", key=key, team=team)
            except Exception as problem:
                st.error(tracing.hide(f"Could not start: {problem}")[:600])
            else:
                st.session_state.exams = count + 1
                st.rerun()


KINDS = {"TICKET": "🎫 Ticket", "SIGN": "📈 Health", "ALARM": "🚨 Alarm", "LIVE": "🚀 Went live", "MERGED": "🔀 Merged"}


def snapshot_page():
    st.header("Health snapshot")
    st.write("The standard tests, collected by our own code. No AI is used, it is free, and nothing goes to your database.")
    with st.form("snapshot"):
        cells = st.columns([1, 1.3, 1.5, 1], vertical_alignment="bottom")
        ticket = cells[0].text_input("Ticket", "T427839").strip().upper()
        moment = cells[1].text_input("Pretend it is (UTC)", **WHEN)
        service = cells[2].text_input("Service", placeholder="Leave empty to find it").strip()
        go = cells[3].form_submit_button("Take snapshot", type="primary", width="stretch")
    if go:
        with st.status("Working", expanded=True) as status:
            try:
                st.session_state.shot = watch.snapshot(ticket, moment_of(ticket, moment), service or None, say=st.write)
                st.session_state.old_shot = None
                status.update(label="Done", state="complete", expanded=False)
            except Exception as problem:
                status.update(label="Stopped", state="error")
                st.error(tracing.hide(f"{type(problem).__name__}: {problem}")[:600])
                return
    saved = sorted(watch.SNAPSHOTS.glob("*.json"), reverse=True)
    if saved:
        chosen = st.selectbox("Or open an earlier snapshot", saved, index=None, format_func=lambda f: f.stem, key="old_shot")
        if chosen:
            st.session_state.shot = json.loads(chosen.read_text(encoding="utf-8"))
    shot = st.session_state.get("shot")
    if not shot:
        return
    if not shot["evidence"]:
        weak = ", ".join(name for name, *_ in shot["candidates"][:5])
        st.warning("No service clearly fits this ticket, so there is no map. It may be a request or a software bug. If it is about a service, type its name "
                   f"above and try again. Weak matches: {weak or 'none'}")
        st.code(shot["ticket_text"], language=None, wrap_lines=True)
        return
    health, story, *more = shot["evidence"]  # an older snapshot has no alarms
    others = ", ".join(name for name, *_ in shot["candidates"] if name != shot["service"])
    st.subheader(f"{shot['ticket']}: {shot['service']}")
    st.caption(f"Taken in {shot['seconds']} s with {shot['requests']} web requests. Is this the wrong service? Others that fit: {others or 'none'}")

    timeline, signs, reading, ticket_text = st.tabs(["What happened, in order", "Vital signs", "What the AI would read", "The ticket"])
    with timeline:
        kinds = st.multiselect("Show", list(KINDS), list(KINDS), format_func=KINDS.get)
        st.dataframe([{"Time (UTC)": when, "What": KINDS[kind], "Details": text} for when, kind, text in story["data"]["events"] if kind in kinds],
                     hide_index=True, height="content", column_config={"Details": st.column_config.TextColumn(width="large")})
        st.caption("Close together is not proof. It only shows where to look.")
    with signs:
        for sign in health["data"]["signs"]:
            st.markdown(f"**{sign['name']}** {sign['unit']}")
            left, right = st.columns(2)
            for column, period, title in ((left, "month", "Last 30 days"), (right, "day", "Last 24 hours")):
                rows = [{"time": datetime.fromtimestamp(t, timezone.utc).replace(tzinfo=None), "site": place, "value": v}
                        for place, found in sign["where"].items() for t, v in found[period]["points"]]
                column.caption(f"{title} (UTC)")
                column.line_chart(rows, x="time", y="value", color="site", x_label="", y_label="", height=190)
    with reading:
        text = "\n\n".join(e["summary"] for e in (health, story, *more))
        st.write(f"{len(text):,} characters, about {round(len(text) / 3.3):,} tokens. Could **you** form a theory from this?")
        st.code(text, language=None, wrap_lines=True)
    with ticket_text:
        st.code(shot["ticket_text"], language=None, wrap_lines=True)


def screen(run):
    if watch.current is run and run.saved and st.session_state.get("live") == run.started:
        st.session_state.live = None
        st.rerun()  # it just ended, so bring back the Start button
    top(run)
    if run.status == "running":  # every refresh sends the page again, so keep it light until the run has ended
        st.caption("The other tabs appear when the run ends.")
        trail_tab(run)
        return
    names = {"Trail": trail_tab, "Answers": answers_tab, "The map": map_tab, "Steps": steps_tab, "Before and after cleaning": cleaning_tab, "Prompts": prompts_tab, "Tokens and cost": cost_tab, "Report": report_tab, "My notes": notes_tab}
    for tab, draw in zip(st.tabs(list(names)), names.values()):
        with tab:
            draw(run)


connect_tracing()
showing = left_side()
if st.session_state.page == SNAPSHOT:
    snapshot_page()
elif st.session_state.page == EXAM:
    exam_page()
elif st.session_state.page == ALL:
    all_page()
elif showing is None:
    st.header("Start a run on the left")
    st.write("Begin with the script. It is free, reads the real ticket and shows you the exact prompt that GPT would get.")
else:
    running = showing.status == "running"
    if running:
        st.session_state.live = showing.started
    # While a run is going, only this part of the page refreshes, every two seconds.
    st.fragment(screen, run_every=2 if running else None)(showing)
