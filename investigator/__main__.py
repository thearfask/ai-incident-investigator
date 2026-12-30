"""Runs the investigator from the command line.

  python -m investigator setup
  python -m investigator rehearse T427839 "2026-06-01 18:17"         free: tests everything without AI
  python -m investigator investigate T427839 "2026-06-01 18:17"      PAID: the agent, after you type yes
  python -m investigator report T427839                              free: shows the latest saved report
  python -m investigator serve                                       the online version, on this computer: http://localhost:8000/docs
  python -m investigator mcp                                         for an AI assistant on this computer, which starts it itself
  python -m investigator tools
  python -m investigator ask T427839 "2026-06-01 18:17" read_ticket
  python -m investigator ask T427839 "2026-06-01 18:17" search_deployments words=eventstreams start=2026-05-07 end=2026-05-08
"""
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from . import tracing
from .gateway import Gateway
from .sources import HttpClient
from .storage import open_store
from .tools import TOOLS


def time_limit(text):
    """'18:17' means the whole of that minute, because tickets are opened part-way through one."""
    if text == "now":
        return datetime.now(timezone.utc)
    moment = datetime.fromisoformat(text).replace(tzinfo=timezone.utc)
    return moment if text.count(":") >= 2 else moment.replace(second=59)


def read_arguments(pairs):
    """Turns words=a,b start=2026-05-07 into the form the tools expect."""
    arguments = {}
    for pair in pairs:
        name, found, value = pair.partition("=")
        if not found:
            sys.exit(f"Write arguments as name=value, not '{pair}'")
        arguments[name] = [w for w in value.split(",") if w] if name == "words" else value
    return arguments


def ask(store, ticket, moment, tool, *pairs):
    as_of, case = time_limit(moment), store.case(ticket)
    version = store.running(case["id"])
    # Carry on with the open version if it has the same time limit, otherwise start the next one.
    if version and version["as_of"] != as_of:
        store.finish_version(version["id"])
        version = None
    version = version or store.start_version(case["id"], as_of)
    http = HttpClient(f"incident-investigator/0.1 (personal research project; {os.environ['CONTACT_EMAIL']})")
    gateway = Gateway(store, http, ticket, version, os.environ["PHABRICATOR_TOKEN"], max_steps=200)
    answer = gateway.call(tool, read_arguments(pairs))

    print(f"{ticket}, version {version['number']}, time limit {as_of:%Y-%m-%d %H:%M} UTC")
    print(f"{tool}: {answer['status']}" + (f". {answer['message']}" if answer["message"] else ""))
    for item in answer["evidence"]:
        print(f"\n{'-' * 70}\n{item['id']}  {item['source']}  [{item['kind']}, {item['quality']}]  {item['happened_at'] or ''}")
        print(item["summary"])
        print(item["link"] or "")
    print(f"\nWeb requests: {gateway.http.fetched}, answered from the cache: {gateway.http.from_cache}")


def show(report):
    print(f"\n{'=' * 70}\n{report['summary']}")
    if report["changed_since_last"]:
        print(f"\nChanged since the last report: {report['changed_since_last']}")
    if report.get("findings"):
        print("\nWhat we know\n" + "\n".join(f"- {f['fact']} ({', '.join(f['evidence'])})" for f in report["findings"]))
    print("\nPossible causes" if report["causes"] else "\nThe cause cannot be told from the data we can reach.")
    for number, cause in enumerate(report["causes"], 1):
        print(f"{number}. [{cause['confidence']}] {cause['cause']}\n   {cause['explanation']} ({', '.join(cause['evidence'])})")
        if cause["reviewer_note"]:
            print(f"   Reviewer: {cause['reviewer_note']}")
    for title, lines in (("Timeline", [f"{m['when']}: {m['what']} ({', '.join(m['evidence'])})" for m in report["timeline"]]),
                         ("Could not check", report["could_not_check"]), ("Next steps", report["next_steps"]),
                         ("Removed by the reviewer", [f"{r['cause']} ({r['reason']})" for r in report["removed"]])):
        if lines:
            print(f"\n{title}\n" + "\n".join(f"- {line}" for line in lines))
    print(f"\n{report['questions']} questions, about ${report['cost']:.3f}, using {' and '.join(report['models'])}")


def agree_to_spend(model, checker, max_cost):
    """Nothing is spent unless a person at the keyboard types yes. There is no way to skip this."""
    print(f"This uses paid AI: {model} and {checker}. Spending limit for this run: ${max_cost:.2f}.")
    if not sys.stdin.isatty():
        sys.exit("Stopped: only a person can approve spending, by typing yes in a terminal. Nothing was spent.")
    if input("Type yes to continue: ").strip().lower() != "yes":
        sys.exit("Stopped. Nothing was spent.")


def run_agent(ticket, moment, rehearsal=False):
    # Loaded here so that the other commands do not need the AI packages.
    from . import watch
    from .model import CHEAPEST
    max_cost = float(os.environ.get("MAX_COST", 0.05))
    if not rehearsal:
        agree_to_spend(os.environ.get("AI_MODEL", CHEAPEST), os.environ.get("AI_CHECKER", CHEAPEST), max_cost)
    tracing.start()
    if rehearsal:
        print(tracing.check())
    # A rehearsal keeps nothing in the database, so it can never touch a real investigation.
    run = watch.start(ticket, time_limit(moment), paid=not rehearsal, approved=not rehearsal, keep=not rehearsal,
                      max_steps=int(os.environ.get("MAX_STEPS", 20)), max_cost=max_cost, purpose="Started from the command line", say=print)
    while not run.saved:
        try:
            time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nStopping. The step in progress finishes first.")
            run.stop()
    tracing.stop()
    if run.report:
        show(run.report)
    else:
        print(f"\n{run.status.capitalize()}: {run.error}")
    print(f"Recorded in data/runs/{run.file.name}")


def show_saved(store, ticket):
    case = store.case(ticket)
    unfinished = store.running(case["id"])
    if unfinished:
        print(f"Version {unfinished['number']} is unfinished: {len(store.steps(unfinished['id']))} questions asked so far.")
    report = store.report_before(case["id"], datetime.max.replace(tzinfo=timezone.utc))
    show(report) if report else print("There is no finished report for this ticket yet.")


def main():
    command, *rest = sys.argv[1:] or ["help"]
    if command == "tools":
        for tool in TOOLS.values():
            print(f"{tool.name:<20} {tool.purpose}\n{'':<20} needs: {', '.join(tool.arguments.model_fields) or 'nothing'}")
        return
    if {"setup": 0, "serve": 0, "mcp": 0, "ask": 3, "report": 1, "rehearse": 2, "investigate": 2}.get(command, 99) > len(rest):
        sys.exit(__doc__)
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    if command == "serve":
        import uvicorn
        uvicorn.run("investigator.server:app", host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
        return
    if command == "mcp":  # nothing may be printed here: the assistant reads everything this program writes
        import asyncio
        from .server import run_on_this_computer
        asyncio.run(run_on_this_computer())
        return
    if command in ("rehearse", "investigate"):
        run_agent(*rest[:2], rehearsal=command == "rehearse")
        return
    store = open_store(os.environ["DATABASE_URL"])
    try:
        store.set_up()
        if command == "setup":
            print("Connected, and the tables are ready.")
        elif command == "report":
            show_saved(store, rest[0])
        else:
            ask(store, *rest)
    finally:
        store.close()


if __name__ == "__main__":
    main()
