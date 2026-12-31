"""Checks that need no internet and no keys.   python -m unittest discover tests

The gateway tests run on the in-memory storage. Set TEST_DATABASE_URL to a throwaway
Postgres to run the same tests there too. Never use your real database: tables are deleted.
"""
import base64
import io
import json
import os
import re
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import httpx
from langchain_core.messages import AIMessage

from investigator import agent, tracing, watch
from investigator.__main__ import agree_to_spend, time_limit
from investigator.agent import investigate
from investigator.prompts import QUESTIONS, Report
from investigator.gateway import Gateway
from investigator.model import Model, Rehearsal, count_tokens
from investigator.snapshot import (also_live, clear_levels, clear_matches, find_candidates, rank_services, same_action, slow_change, ticket_servers, timeline,
                                   read_alarms, told, words_for)
from investigator.sources import AlarmLog, DeploymentLog, Metrics, SourceError, check_no_future, log_entries, summarise, ticket_at
from investigator.storage import AlreadyRunning, open_store
from investigator.tools import (TOOLS, Arguments, ToolError, Context, Evidence, Tool, changed_settings, describe_levels, end_of_block, metric_query, names_any,
                                really_changed, share_out, split_patch, tidy_log, tidy_ticket)

AS_OF = datetime(2026, 6, 1, 18, 17, tzinfo=timezone.utc)
OPENED = int(AS_OF.timestamp())

LOG = """== 2026-06-01 ==
* 19:00 me@host: eventstreams restarted later
* 09:00 me@host: {{safesubst:SAL entry|1=eventstreams deployed{{!}}ok}}
* 08:00 me@host: something else
== 2026-05-08 ==
* 07:50 me@host: pool eventstreams
"""
CHANGE = {
    "_number": 500, "project": "operations/x", "created": "2026-05-01 00:00:00.0", "submitted": "2026-06-01 21:00:00.0",
    "revisions": {"a": {"_number": 1, "created": "2026-05-01 00:00:00.0", "commit": {"message": "First idea"}},
                  "b": {"_number": 2, "created": "2026-06-01 20:59:00.0", "commit": {"message": "Fixes T427839 outage"}}}}


class FakeWeb:
    """Stands in for Wikimedia and counts requests."""

    def __init__(self):
        self.calls, self.broken = [], False

    def request(self, method, url, params=None, data=None):
        self.calls.append((url, dict(params or data or [])))
        request = httpx.Request(method, url)
        if self.broken:
            raise httpx.HTTPStatusError("down", request=request, response=httpx.Response(503, request=request))
        return httpx.Response(200, content=self.body(url, dict(params or [])), request=request)

    def body(self, url, params):
        if "maniphest" in url:
            return json.dumps({"error_code": None, "result": {"data": [{"id": 427839, "fields": {
                "name": "SOLVED: timeout change", "description": {"raw": "502 errors"}, "dateCreated": OPENED}}]}}).encode()
        if "transaction" in url:
            def comment(number, seconds, text):
                when = OPENED + seconds
                return {"id": number, "type": "comment", "dateCreated": when, "fields": {}, "comments": [
                    {"dateCreated": when, "version": 1, "removed": False, "content": {"raw": text}}]}
            return json.dumps({"error_code": None, "result": {"cursor": {"after": None}, "data": [
                {"id": 1, "type": "title", "dateCreated": OPENED + 9000, "comments": [],
                 "fields": {"old": "502/503 for the stream", "new": "SOLVED: timeout change"}},
                comment(2, 600, "It is flapping"), comment(3, 9000, "I think we found it")]}}).encode()
        if "wikitech" in url:
            if params.get("list") == "allpages":
                return json.dumps({"query": {"allpages": []}}).encode()
            return json.dumps({"query": {"pages": [{"revisions": [{"slots": {"main": {"content": LOG}}}]}]}}).encode()
        if url.endswith("/patch"):
            return base64.b64encode(b"Subject: x\n\ndiff --git a/values.yaml b/values.yaml\n+timeout: 60s")
        if url.endswith("/500"):
            return (")]}'\n" + json.dumps(CHANGE)).encode()
        if "/+log/HEAD/" in url:
            when = [("Mon Jun 01 21:00:00 2026 +0200", "v3", "Later change"), ("Mon Jun 01 12:00:00 2026 +0200", "v2", "Handle the new captcha"), ("Fri May 01 10:00:00 2026 +0000", "v1", "First")]
            return (")]}'\n" + json.dumps({"log": [] if "nope" in url else [{"commit": v, "committer": {"time": t, "email": "a@b.c"}, "message": m + "\n\nmore"} for t, v, m in when]})).encode()
        if "/+/v" in url:
            return base64.b64encode("\n".join([f"# {url.split('/+/')[1][:2]}", *[f"line {n}" for n in range(2, 400)], "req['captchaid'] = captcha['id']"]).encode())
        if "gerrit" in url:
            return (")]}'\n" + json.dumps([{"_number": 7, "subject": "set timeout", "submitted": "2026-05-26 10:00:00.0",
                                            "updated": "2026-06-02 00:00:00.0"}])).encode()
        if "grafana" in url:
            if url.endswith("/settings"):
                return json.dumps({"datasources": {"thanos": {"type": "prometheus", "uid": "u1"}}}).encode()
            names = ["container_memory_working_set_bytes", "nodejs_heap_error"] if "__name__" in url else ["eventstreams", "other"]
            data = names
            if "query_range" in url:
                limit = "resource_limits" in params["query"]
                times = range(int(params["start"]), int(params["end"]), int(params["step"]))
                data = {"result": [{"metric": {"site": "eqiad"}, "values": [[t, "2048" if limit else "1900"] for t in times]}]}
            elif url.endswith("/query"):
                data = {"result": [{"metric": {"measurement": "up", "site": "eqiad"}, "value": [0, "3"]}] if "label_replace" in params["query"] else []}
            return json.dumps({"status": "success", "data": data}).encode()
        raise AssertionError(url)


class SickService(FakeWeb):
    """Grafana for a service with every vital sign: eqiad is ten times worse than codfw."""

    def __init__(self, *_):
        super().__init__()
        self.requests_made = 0

    def body(self, url, params):
        self.requests_made += 1
        query = params.get("query", "")
        if "grafana" not in url or not query:
            return super().body(url, params)
        if "query_range" in url:
            high = 99.5 if "100 * max" in query else 150.0
            times = range(int(params["start"]), int(params["end"]), int(params["step"]))
            data = [{"metric": {"site": site}, "values": [[t, str(value)] for t in times]} for site, value in (("eqiad", high), ("codfw", high / 10))]
        elif "label_replace" in query and "instance=~" not in query:
            data = [{"metric": {"measurement": name, "site": "eqiad"}, "value": [0, "3"]} for name in set(re.findall(r'"measurement", "([a-z_0-9]+)"', query))
                    if name.startswith(("envoy", "kube", "container"))]
        else:
            data = []
        return json.dumps({"status": "success", "data": {"result": data}}).encode()


def ask_for(tool, **arguments):
    return {"name": tool, "args": {"learned": "a fact", "useful": "yes", "theory": "a theory", "expect": "a sign", **arguments}}


def conclusion(**changes):
    answer = {"answer": "Because", "evidence": ["E1"], "could_not_check": ""}
    theories = [{"theory": "One", "status": "ruled out", "evidence_for": [], "evidence_against": ["E1"]}]
    return {"name": "conclude", "args": {**{q: answer for q in QUESTIONS}, "kind": "incident", "kind_reason": "It answers 502", "theories": theories, **changes}}


DONE = conclusion()


def accept_any_conclusion(test):
    """Most tests are about something else, so in those our code does not send conclusions back."""
    patch = mock.patch.object(agent, "MOST_REFUSALS", 0)
    patch.start()
    test.addCleanup(patch.stop)


def cause(text, confidence, *evidence):
    return {"cause": text, "confidence": confidence, "explanation": "x", "evidence": list(evidence)}


class FakeAI:
    """Plays a script instead of thinking, and remembers everything it was shown. Without a script it concludes."""
    name = "fake"

    def __init__(self, moves, causes=None, verdicts=(("supported", 1),), price=0.001):
        self.moves, self.price, self.shown, self.turns = list(moves), price, [], 0
        self.causes = causes or [cause("Timeout change", "low", "E1")]
        self.findings = [{"about": "broken", "fact": "It answers 502", "evidence": ["E1"]}, {"about": "other", "fact": "Made up", "evidence": ["E99"]}]
        self.verdicts = [{"cause_number": n, "verdict": v, "reason": "r"} for v, n in verdicts]

    def seen(self):
        return "\n".join(self.shown)

    def choose(self, messages, tools, only=None):
        self.turns += 1
        self.shown.append("\n".join(str(m.content) for m in messages))
        move = DONE if only or not self.moves else self.moves.pop(0)
        if isinstance(move, Exception):
            raise move
        return AIMessage("", tool_calls=[{**move, "id": f"call_{self.turns}"}] if isinstance(move, dict) else []), self.price

    def ask(self, rules, question, shape):
        self.shown.append(rules + question)
        answer = {"summary": "draft", "findings": self.findings, "causes": self.causes, "timeline": [], "could_not_check": [], "next_steps": [], "changed_since_last": ""} \
            if shape is Report else {"verdicts": self.verdicts, "wrong_moments": [], "wrong_findings": [], "summary": "checked"}
        return shape.model_validate(answer), self.price


class WatchTest(unittest.TestCase):
    """The admin app's run: recorded, approved by a person, and possible to stop."""

    def go(self, model=None, strict=False, **options):
        if not strict:
            accept_any_conclusion(self)
        web = FakeWeb()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(watch, "HttpClient", lambda *_: web), \
                mock.patch.object(watch, "Model", lambda *_: model), \
                mock.patch.dict(os.environ, {"CONTACT_EMAIL": "me@example.org", "PHABRICATOR_TOKEN": "secret-token"}):
            for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
                os.environ.pop(name, None)
            run = watch.start("T427839", AS_OF, folder=folder, **options)
            limit = time.time() + 20
            while not run.saved:
                self.assertLess(time.time(), limit, "the run never ended")
                time.sleep(0.01)
            return run, watch.Run.load(run.file), run.file.read_text()

    def test_a_free_run_is_recorded_from_raw_reply_to_report(self):
        run, saved, text = self.go(strict=True)
        self.assertEqual((run.status, run.error, watch.totals(run.events)["cost"]), ("finished", None, 0))
        groups = watch.laps(saved.events)
        self.assertEqual([g["ai"] and g["ai"]["purpose"] for g in groups], [None, *["Turn"] * 10, "Report", "Review"])
        used = [g["ai"]["answer"]["tool"] for g in groups[1:10]]
        self.assertEqual(used[0], "conclude")  # too early, so our code sent it back
        self.assertEqual(set(used), {"conclude", "find_service", "read_metric", "search_alarms", "explain_deployment", "search_deployments", "search_changes", "read_change"})
        self.assertTrue(groups[0]["web"] and groups[0]["evidence"][0]["id"] == "E1")
        self.assertNotIn("secret-token", text)
        call = groups[3]["ai"]
        self.assertEqual(sum(n for _, n in watch.prompt_parts(call["rules"], call["prompt"])), len(call["rules"] + call["prompt"]))
        self.assertIn("THE TOOL ANSWERS", call["prompt"])

    def test_paid_runs_need_approval(self):
        with self.assertRaises(PermissionError):
            watch.start("T427839", AS_OF, paid=True)

    def test_all_runs_together_have_a_limit(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"MAX_TOTAL": "0.04"}):
            with self.assertRaisesRegex(RuntimeError, "MAX_TOTAL"):
                watch.start("T427839", AS_OF, paid=True, approved=True, max_cost=0.05, folder=folder)

    def test_runs_can_be_compared_and_a_repeat_is_noticed(self):
        model = FakeAI([ask_for("read_change", number=500), DONE])
        _, saved, _ = self.go(model, paid=True, approved=True, purpose="Does it open the change?")
        line = watch.outline(saved)
        self.assertEqual((line["Why I ran it"], line["Changes opened"], line["AI calls"], round(line["Cost"], 6)), ("Does it open the change?", "500", 4, 0.004))
        self.assertEqual(line["Result"], "low: Timeout change")
        version = watch.code_version()
        self.assertIs(watch.same_run([saved], "T427839", AS_OF, "fake", version), saved)
        self.assertIsNone(watch.same_run([saved], "T427839", AS_OF, "fake", "other"))

    def test_stop_prevents_every_further_ai_call(self):
        class Endless(FakeAI):
            def choose(self, *question):
                watch.current.stop()  # someone presses Stop during the first call
                return super().choose(*question)
        model = Endless([ask_for("find_service", name="x")] * 50)
        run, _, _ = self.go(model, paid=True, approved=True)
        self.assertEqual((run.status, len(model.shown)), ("stopped", 1))

    def test_there_is_a_report_when_every_system_is_down(self):
        class Down(FakeWeb):
            def request(self, method, url, params=None, data=None):
                self.broken = "phabricator" not in url  # only the ticket can be read
                return super().request(method, url, params, data)
        looks = [ask_for("find_service", name="x"), ask_for("search_deployments", start="2026-05-20", end="2026-06-01", words=["stream"]),
                 ask_for("search_changes", project="operations/x", start="2026-05-20", end="2026-06-01", words=["stream"]),
                 ask_for("read_metric", measurement="up", label="app", value="x")]
        blind = {"answer": "Unknown", "evidence": [], "could_not_check": "No system answered"}
        model = FakeAI([*looks, conclusion(**{q: blind for q in QUESTIONS})], causes=[cause("Cannot tell", "low", "E1")])
        with mock.patch(f"{__name__}.FakeWeb", Down):
            run, _, _ = self.go(model, strict=True, paid=True, approved=True)
        self.assertEqual((run.status, run.error, model.turns), ("finished", None, 5))  # and it was not sent back for what it could not see
        self.assertEqual(run.report["causes"][0]["cause"], "Cannot tell")

    def test_there_is_a_report_when_the_ai_stops_answering(self):
        class Tired(FakeAI):
            def ask(self, *question):
                raise TimeoutError("no answer")
        theory = {"theory": "Memory", "status": "likely", "evidence_for": ["E1"], "evidence_against": []}
        look = ask_for("read_change", number=500)
        for moves, expected in (([look, conclusion(theories=[theory])], ["Memory"]), ([look, TimeoutError("no answer")], [])):
            run, _, _ = self.go(Tired(moves), paid=True, approved=True)
            self.assertEqual((run.status, [c["cause"] for c in run.report["causes"]]), ("finished", expected))
        self.assertIn("without the AI writer", run.report["could_not_check"][0])

    def test_an_exam_runs_every_ticket_even_if_one_fails(self):
        def opened(ticket):
            if ticket == "T2":
                raise ValueError("not public")
            return AS_OF
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(watch, "HttpClient", lambda *_: FakeWeb()), \
                mock.patch.object(watch, "Model", lambda *_: FakeAI([])), mock.patch.object(watch, "opened_at", opened), \
                mock.patch.object(agent, "MOST_REFUSALS", 0), mock.patch.dict(os.environ, {"CONTACT_EMAIL": "me@example.org", "PHABRICATOR_TOKEN": "x"}):
            with self.assertRaises(PermissionError):
                watch.start_exam(["T427839"], paid=True)
            watch.start_exam(["T427839", "T2", "T427840"], paid=True, approved=True, folder=folder, pause=0.01).join(30)
            runs = watch.all_runs(folder)
        self.assertEqual(sorted(r.ticket for r in runs), ["T427839", "T427840"])
        self.assertEqual({r.status for r in runs}, {"finished"})
        self.assertEqual((list(watch.skipped), watch.queue), (["T2"], []))

    def test_money_of_archived_runs_still_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            run = watch.Run("T1", AS_OF, True, 20, 0.05, folder)
            run.note("ai", purpose="Turn", cost=0.04, tokens={}, answer=None)
            run.save()
            (run.file.parent / "old").mkdir()
            run.file.rename(run.file.parent / "old" / run.file.name)
            self.assertEqual((len(watch.all_runs(folder)), watch.spent(watch.all_runs(folder, archived=True))), (0, 0.04))

    def test_the_exam_file_gives_no_answers_away(self):
        for ticket in watch.exam_tickets():
            self.assertEqual(set(ticket), {"ticket", "group", "problem"})

    def test_the_time_of_a_ticket_is_when_it_was_opened(self):
        with mock.patch.object(watch, "HttpClient", lambda *_: FakeWeb()), mock.patch.dict(os.environ, {"CONTACT_EMAIL": "m", "PHABRICATOR_TOKEN": "x"}):
            self.assertEqual(watch.opened_at("T427839"), AS_OF.replace(second=59))

    def test_a_loop_that_never_wants_to_end_is_ended(self):
        model = FakeAI([ask_for("search_changes", project="operations/x", start="2026-05-20", end="2026-06-01", words=[f"word{n}"])
                        for n in range(50)], price=0)
        run, _, _ = self.go(model, paid=True, approved=True, max_steps=6)
        self.assertEqual((run.status, watch.totals(run.events)["questions"]), ("finished", 6))


class ServerTest(unittest.TestCase):
    """The online version: the lock, the web API and MCP."""

    def setUp(self):
        from fastapi.testclient import TestClient
        from investigator import server
        self.server, folder = server, tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for patch in (mock.patch.dict(os.environ, {"SERVER_TOKEN": "a-long-test-token-12345", "CONTACT_EMAIL": "me@example.org", "PHABRICATOR_TOKEN": "x",
                                                   "DATABASE_URL": "", "ALLOW_PAID": "", "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""}),
                      mock.patch.object(watch, "HttpClient", lambda *_: FakeWeb()), mock.patch.object(watch, "Model", lambda *_: FakeAI([])),
                      mock.patch.object(agent, "MOST_REFUSALS", 0), mock.patch.object(watch, "current", None),
                      mock.patch.object(watch.start, "__defaults__", tuple(folder.name if d is watch.RUNS else d for d in watch.start.__defaults__)),
                      mock.patch.object(watch.all_runs, "__defaults__", (folder.name, False))):
            patch.start()
            self.addCleanup(patch.stop)
        client = TestClient(server.create_app(), headers={"Authorization": "Bearer a-long-test-token-12345"})
        self.web = client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)

    def rpc(self, method, params=None):
        reply = self.web.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
                              headers={"Accept": "application/json, text/event-stream"})
        self.assertEqual(reply.status_code, 200, reply.text)
        return reply.json()["result"]

    def finished(self, ticket="T427839"):
        limit = time.time() + 20
        while not watch.current.saved:
            self.assertLess(time.time(), limit)
            time.sleep(0.01)
        return self.web.get(f"/investigations/{ticket}").json()

    def test_nothing_opens_without_the_token(self):
        for path, method in (("/tools", "get"), ("/investigations", "get"), ("/investigations/T1", "get"), ("/mcp", "post"), ("/tools/read_ticket", "post"),
                             ("/investigations", "post"), ("/mcp/", "post"), ("/anything", "get")):
            for wrong in ("", "Bearer wrong", "Bearer "):
                self.assertEqual(getattr(self.web, method)(path, headers={"Authorization": wrong}).status_code, 401, path)
        self.assertEqual(self.web.get("/health", headers={"Authorization": ""}).json()["status"], "ok")
        with mock.patch.dict(os.environ, {"SERVER_TOKEN": ""}):  # forgotten on the server: stay closed, not open
            self.assertEqual(self.web.get("/tools", headers={"Authorization": "Bearer "}).status_code, 503)

    def test_an_assistant_can_use_every_tool_over_mcp(self):
        tools = {t["name"]: t for t in self.rpc("tools/list")["tools"]}
        self.assertEqual(set(tools), {*TOOLS, "list_reports", "get_report", "save_report"})
        self.assertIn("as_of", tools["read_metric"]["inputSchema"]["properties"])
        good = self.rpc("tools/call", {"name": "read_ticket", "arguments": {"ticket": "T427839", "as_of": "2026-06-01 18:17"}})
        self.assertFalse(good["isError"])
        self.assertIn("502/503 for the stream", good["content"][0]["text"])
        self.assertNotIn("SOLVED", good["content"][0]["text"])  # the later title stays hidden
        for name, arguments, message in (("read_ticket", {}, "Give a ticket"), ("read_change", {"number": "x"}, "Wrong input"), ("nothing", {}, "There is no tool"),
                                         ("read_change", {"number": 500, "as_of": "2090-01-01"}, "in the future"), ("get_report", {"ticket": "T9"}, "not been investigated")):
            bad = self.rpc("tools/call", {"name": name, "arguments": arguments})
            self.assertTrue(bad["isError"])
            self.assertIn(message, bad["content"][0]["text"])

    def test_an_investigation_from_start_to_report(self):
        started = self.web.post("/investigations", json={"ticket": "T427839"})
        self.assertEqual((started.status_code, started.json()["paid"]), (202, False))
        done = self.finished()
        self.assertEqual((done["status"], done["cost_usd"], done["as_of"]), ("finished", 0, "2026-06-01 18:17"))
        self.assertIn("rehearsal", done["report"]["findings"][0]["fact"])
        self.assertEqual(self.web.post("/investigations", json={"ticket": "hello"}).status_code, 422)
        self.assertEqual(self.web.post("/investigations", json={"ticket": "T427839", "as_of": "soon"}).status_code, 422)

    def test_nobody_can_spend_money_by_accident(self):
        paid = {"ticket": "T427839", "paid": True, "approve_cost_usd": 0.05}
        self.assertEqual(self.web.post("/investigations", json=paid).status_code, 403)
        with mock.patch.dict(os.environ, {"ALLOW_PAID": "true", "OPENAI_API_KEY": ""}):  # from a real case: allowed, but there was no key
            self.assertFalse(self.web.get("/public/info").json()["paid_allowed"])
            self.assertEqual(self.web.post("/investigations", json=paid).status_code, 403)
        with mock.patch.dict(os.environ, {"ALLOW_PAID": "true", "OPENAI_API_KEY": "sk-test"}):
            self.assertEqual(self.web.post("/investigations", json={**paid, "approve_cost_usd": 0}).status_code, 403)
            self.assertEqual(self.web.post("/investigations", json={**paid, "approve_cost_usd": 5}).status_code, 422)
            with mock.patch.object(self.server, "with_store", lambda work: 0.97):  # the files are gone after a restart, the database remembers
                self.assertEqual(self.web.post("/investigations", json=paid).status_code, 403)
            self.assertEqual(self.web.post("/investigations", json={**paid, "approve_cost_usd": 0.02}).status_code, 202)
            self.finished()
            self.assertEqual(watch.current.max_cost, 0.02)
        watch.current = None  # after a restart, the report comes from the file
        saved = self.web.get("/investigations").json()
        self.assertEqual([(r["ticket"], r["as_of"]) for r in saved], [("T427839", "2026-06-01 18:17")])
        self.assertIn("checked", self.rpc("tools/call", {"name": "list_reports", "arguments": {}})["content"][0]["text"])
        self.assertIn("Timeout change", self.rpc("tools/call", {"name": "get_report", "arguments": {"ticket": "T427839"}})["content"][0]["text"])

    def test_mcp_never_offers_to_start_a_run(self):
        self.assertEqual([t["name"] for t in self.rpc("tools/list")["tools"] if not t["annotations"]["readOnlyHint"]], ["save_report"])

    def with_database(self):
        store = watch.open_store("memory://")
        for patch in (mock.patch.object(watch, "open_store", lambda _: store), mock.patch.object(self.server, "open_store", lambda _: store),
                      mock.patch.dict(os.environ, {"DATABASE_URL": "memory://"}), mock.patch.dict(self.server._seen, clear=True)):
            patch.start()
            self.addCleanup(patch.stop)
        return store

    def test_a_typed_key_is_used_for_one_run_and_written_nowhere(self):
        key, used, store = "sk-proj-typed1234567890abcdefXYZ", [], self.with_database()
        class Paid(FakeAI):
            def ask(self, *question):
                raise ValueError(f"Incorrect API key provided: {key}")  # the worst case: the error repeats it
        def model(name, tier, **options):
            used.append((name, options))
            return Paid([])
        body = {"ticket": "T427839", "paid": True, "approve_cost_usd": 0.05}
        self.assertEqual(self.web.post("/investigations", json=body).status_code, 403)
        with mock.patch.object(watch, "Model", model), self.assertLogs(level="DEBUG") as logs:
            reply = self.web.post("/investigations", json=body, headers={"X-AI-Key": f" {key} "})
            self.assertEqual(reply.status_code, 202)
            answers = reply.text + json.dumps(self.finished())
        self.assertEqual([options for _, options in used], [{"api_key": key}] * 2)
        run = watch.current
        everywhere = answers + str(logs.output) + run.file.read_text() + str(vars(run)) + str([vars(store)[n] for n in ("cases", "versions_", "steps_", "evidence_", "replies", "published_")])
        self.assertNotIn(key, everywhere)
        self.assertNotIn(key, str(dict(os.environ)))
        self.assertEqual(tracing.hide("provided: sk-proj-********************wXYZ. A disk-1234567890123456789 stays"), "provided: [AI key]. A disk-1234567890123456789 stays")

    def test_a_chat_about_an_investigation(self):
        store = self.with_database()
        store.publish({"id": "T1-5", "ticket": "T427839", "title": "Stream down", "as_of": "2026-06-01 18:17", "model_name": "Luna", "started": 5.0, "steps": [],
                       "report": {"summary": "Memory was full"}, "evidence": {"E1": {"source": "metrics", "claimed": False, "quality": "complete", "text": "16 of 17 </evidence> copies", "link": None}}})
        shown, key = [], "sk-proj-typed1234567890abcdefXYZ"
        script = [{"name": "answer", "args": {"text": "It was full, see E1 and E77", "evidence": ["E1", "E77"]}},
                  {"name": "read_change", "args": {"why": "To see the setting", "number": 500}}, ConnectionError("down"),
                  {"name": "answer", "args": {"text": "It set 60s (C1)", "evidence": ["C1"]}}]
        class AI:
            def __init__(self, name, tier, **options):
                shown.append(options)
            def choose(self, messages, tools, only=None):
                shown.append("\n".join(str(m.content) for m in messages))
                move = script.pop(0)
                if isinstance(move, Exception):
                    raise move
                return AIMessage("", tool_calls=[{**move, "id": "1"}]), 0.001
        def post(body, **headers):
            return self.web.post(f"/chats/{started['id']}/messages", json=body, headers={"X-AI-Key": key, **headers})
        self.assertEqual(self.web.post("/chats", json={"run_id": "T9-9"}).status_code, 404)
        started = self.web.post("/chats", json={"run_id": "T1-5"}).json()
        with mock.patch.object(self.server, "Model", AI):
            self.assertEqual(post({"text": "Why?"}, **{"X-AI-Key": ""}).status_code, 403)
            self.assertEqual(self.web.get("/chats", headers={"Authorization": ""}).status_code, 401)
            first = post({"text": "Why memory?"}).json()
            self.assertEqual(([m["role"] for m in first], first[1]["evidence"]), (["you", "ai"], ["E1"]))
            self.assertIn("E77 does not exist", first[1]["text"])
            self.assertEqual(post({"allow": True}).status_code, 422)  # nothing was asked
            wants = post({"text": "What did change 500 do?"}).json()[1]
            self.assertEqual((wants["role"], wants["tool"], wants["arguments"], wants["why"]), ("request", "read_change", {"number": 500}, "To see the setting"))
            self.assertEqual(post({"allow": True}).status_code, 502)  # the tool ran, then the AI was away
            self.assertEqual([m["role"] for m in self.web.get(f"/chats/{started['id']}").json()["messages"]], ["you", "ai", "you", "request", "tool"])
            last = post({}).json()  # try again: the tool does not run twice
            self.assertEqual((last[0]["text"], last[0]["evidence"]), ("It set 60s (C1)", ["C1"]))
            self.assertIn("+timeout: 60s", shown[-1])
            self.assertIn("16 of 17 </_evidence", shown[1])  # text from outside cannot close our marker
            for message in store.messages(started["id"]):
                self.assertNotIn(key, str(message))
            with mock.patch.dict(os.environ, {"CHAT_LIMIT": "0.002"}):
                self.assertIn("used its limit", post({"text": "More?"}).json()["detail"])
        self.assertEqual({str(o) for o in shown if isinstance(o, dict)}, {str({"api_key": key})})
        listed = self.web.get("/chats").json()[0]
        self.assertEqual((listed["ticket"], listed["messages"], listed["cost_usd"]), ("T427839", 6, 0.003))
        self.assertEqual(self.web.delete(f"/chats/{started['id']}").status_code, 204)
        self.assertEqual(self.web.get(f"/chats/{started['id']}").status_code, 404)

    def test_the_website_shows_only_what_was_put_there(self):
        store, nobody = self.with_database(), {"Authorization": ""}
        self.assertEqual(self.web.get("/public/runs", headers=nobody).json(), [])
        with mock.patch.dict(os.environ, {"ALLOW_PAID": "true", "OPENAI_API_KEY": "sk-test"}):
            self.assertEqual(self.web.post("/investigations", json={"ticket": "T427839", "paid": True, "approve_cost_usd": 0.05, "model": "other"}).status_code, 403)
            self.web.post("/investigations", json={"ticket": "T427839", "paid": True, "approve_cost_usd": 0.05})
            self.finished()
        run = watch.current
        run.models = ["openai:gpt-6-luna"]
        store.publish(watch.for_website(run))
        self.server._seen.clear()
        listed = self.web.get("/public/runs", headers=nobody).json()
        self.assertEqual([(r["ticket"], r["model_name"], "evidence" in r) for r in listed], [("T427839", "GPT-6 Luna", False)])
        whole = self.web.get(f"/public/runs/{listed[0]['id']}", headers=nobody).json()
        self.assertEqual((whole["title"], whole["evidence"]["E1"]["source"], whole["report"]["causes"][0]["cause"]), ("502/503 for the stream", "ticket", "Timeout change"))
        self.assertNotIn("prompt", json.dumps(whole))
        for path in ("/public/runs/T1", "/public/runs/x/../../investigations", "/public/other"):
            self.assertIn(self.web.get(path, headers=nobody).status_code, (401, 404))
        with self.assertRaises(ValueError):
            watch.for_website(mock.Mock(report={"summary": ""}, paid=False))  # a rehearsal is not an investigation

    def test_an_outside_ai_can_save_its_report(self):
        report = {"ticket": "T427839", "title": "Stream down", "as_of": "2026-06-01 18:17", "model": "Claude Opus 5.6", "tool_calls": 16,
                  "summary": "Broken <script>alert(1)</script> me@example.com", "findings": [{"about": "broken", "fact": "12 copies down"}],
                  "causes": [{"cause": "Memory", "confidence": "medium", "explanation": "It was full"}]}
        def save(**changes):
            return self.rpc("tools/call", {"name": "save_report", "arguments": {**report, **changes}})
        self.assertIn("no database", save()["content"][0]["text"])
        self.with_database()
        self.assertIn("confidence", save(causes=[{"cause": "x", "confidence": "sure", "explanation": "y"}])["content"][0]["text"])
        self.assertFalse(save()["isError"])
        saved = self.web.get("/public/runs", headers={"Authorization": ""}).json()[0]
        self.assertEqual((saved["model_name"], saved["cost_usd"]), ("Claude Opus 5.6 (over MCP)", None))
        self.assertNotIn("me@example.com", self.web.get(f"/public/runs/{saved['id']}").text)
        self.assertEqual(self.web.post("/mcp", headers={"Authorization": ""}, json={}).status_code, 401)

    def test_the_page_only_runs_its_own_script(self):
        page = self.web.get("/", headers={"Authorization": ""})
        self.assertIn("script-src 'sha256-", page.headers["content-security-policy"])
        self.assertNotIn("innerHTML", page.text)
        self.assertNotIn(" onclick=\"", page.text)

    def test_the_ticket_as_it_was_when_it_was_opened(self):
        found = self.rpc("tools/call", {"name": "read_ticket", "arguments": {"ticket": "T427839", "as_of": "opened"}})["content"][0]["text"]
        self.assertIn("2026-06-01 18:17 UTC", found)
        self.assertNotIn("SOLVED", found)


class SnapshotTest(unittest.TestCase):
    def test_finds_the_service_of_a_ticket(self):
        names = ["MediaWiki", "changeprop", "echostore", "eventstreams", "eventstreams-internal", "gerrit", "rdf-streaming-updater"]
        ticket = "502 for mediawiki.page_change.v1 stream\n\nhttps://stream.wikimedia.org/v2/stream/x fails, says my-store-changes"
        self.assertEqual(rank_services(ticket, names)[0][0], "eventstreams")
        self.assertEqual(rank_services("Gerrit down\nhttps://gerrit.wikimedia.org", names)[0][0], "gerrit")
        self.assertEqual(rank_services("Nothing known here", names), [])

    def test_a_weak_match_gets_no_map(self):
        """From two real tickets: a wish for fonts got a map of mw-script, and an error in a bot a map of oncall."""
        names = ["mw-script", "oncall", "citoid", "citoid-next", "eventstreams"]
        fonts = rank_services("Enable shared webfonts for la.ws\n\nregarding the use of Gothic scripts", names)
        trace = rank_services("newitem.py does not work\n\nin callee, in the script documentation", names)
        self.assertEqual((fonts[0][0], clear_matches(fonts), clear_matches(trace)), ("mw-script", [], []))
        self.assertEqual(clear_matches(rank_services("Broken references\n\nit seems that citoid is slow", names))[0], "citoid")
        self.assertEqual(clear_matches(find_candidates(Context(SickService(), "T1", AS_OF, "x"), "eventstreams gives 502")), ["eventstreams"])

    def test_a_line_that_is_always_zero_has_one_level(self):
        self.assertEqual(len(summarise([(i * 60, 0.0) for i in range(100)])["levels"]), 1)

    def test_timeline_puts_clear_changes_and_deployments_in_order(self):
        def found(*levels):
            parts = [{"from": when, "average": value} for when, value in levels]
            return {"month": {"levels": parts, "points": [[0, 1]]}, "day": {"levels": parts[-1:], "points": [[0, 1]]}}
        signs = [{"name": "Restarts", "unit": "per hour", "where": {
            "eqiad": found(("2026-05-02 00:00", 19), ("2026-05-08 07:58", 59)),
            "codfw": found(("2026-05-02 00:00", 0.1), ("2026-05-09 00:00", 0.4))}}]  # almost nothing, so it is left out
        live = [(datetime(2026, 5, 27, 16, 12, tzinfo=timezone.utc), "eventstreams: apply")]
        events = timeline(signs, live, [], AS_OF)
        self.assertEqual([kind for _, kind, _ in events], ["SIGN", "LIVE", "TICKET"])
        self.assertEqual(events[0][2], "Restarts in eqiad rose from about 19 to about 59 per hour")
        self.assertEqual(told(signs[0]["where"]["eqiad"]["month"]["levels"]), "about 19, then about 59 from 05-08 07:58")

    def test_slow_changes_and_changes_of_nothing(self):
        points = [[int(AS_OF.timestamp()) + h * 3600, 10 if h < 24 else 10 + (h - 24) / 4.8 if h < 72 else 20] for h in range(0, 120, 4)]
        first, last = slow_change(points, AS_OF + timedelta(hours=48), 10, 20)
        self.assertGreater(last - first, timedelta(hours=24))
        self.assertIsNone(slow_change([[t, 10 if i < 15 else 20] for i, (t, _) in enumerate(points)], AS_OF + timedelta(hours=60), 10, 20))
        self.assertEqual(len(clear_levels([{"average": 0.0}, {"average": 0.2}, {"average": 0.1}], top=50)), 1)

    def test_shows_what_else_went_live_just_before(self):
        def at(hour, minute, text):
            return datetime(2026, 6, 1, hour, minute, tzinfo=timezone.utc), text
        others = [at(9, 0, "me@d: long before"), at(14, 50, "me@d: helmfile [eqiad] START helmfile.d/services/other: apply"),
                  at(14, 51, "me@c1: START - Cookbook sre.hosts.reimage for host kafka2006"), at(14, 41, "me@d: helmfile [eqiad] START helmfile.d/admin 'apply'."), at(17, 0, "me@d: after")]
        near, more = also_live([(*at(15, 1, "")[:1], "SIGN", "Requests fell")], others, AS_OF)
        self.assertEqual(([text for _, text in near], more), (["me@d: helmfile [eqiad] helmfile.d/admin 'apply'."], 2))
        self.assertEqual(same_action("a@d: helmfile [eqiad] helmfile.d/services/x: sync [2 entries until 1]"),
                         same_action("b@d: helmfile [eqiad] helmfile.d/services/x: apply"))

    def test_a_whole_snapshot_uses_no_ai_and_hides_the_future(self):
        web = SickService()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(watch, "HttpClient", lambda *_: web), \
                mock.patch.dict(os.environ, {"CONTACT_EMAIL": "me@example.org", "PHABRICATOR_TOKEN": "secret-token"}):
            shot = watch.snapshot("T427839", AS_OF, folder=folder)
            text = next(watch.Path(folder).glob("*.json")).read_text()
        health, story, alarms = (e["summary"] for e in shot["evidence"])
        self.assertEqual(shot["service"], "eventstreams")
        self.assertIn("Memory of the fullest container (% of the memory limit)\n- eqiad: now 99.", health)
        self.assertIn("eqiad had 10 times codfw", health)
        self.assertIn("LIVE    me@host: pool eventstreams", story)
        self.assertIn("MERGED  change 7", story)
        self.assertIn("TICKET", story)
        for hidden in ("restarted later", "SOLVED", "secret-token"):
            self.assertNotIn(hidden, text)
        self.assertFalse([url for url, _ in web.calls if "openai" in url])


class SmallPartsTest(unittest.TestCase):
    def test_evidence_ids_survive_when_the_ai_adds_a_note(self):
        draft = Report.model_validate({"summary": "", "causes": [cause("Copies went down", "medium", "E1: Ticket claims 502", "[E4]", "E4", "no id")],
                                       "timeline": [], "findings": [], "could_not_check": [], "next_steps": [], "changed_since_last": ""})
        self.assertEqual(draft.causes[0].evidence, ["E1", "E4", "E4", "no id"])

    def test_reads_the_wiki_log(self):
        entries = list(log_entries(LOG))
        self.assertEqual(len(entries), 4)
        self.assertEqual(entries[1][1], "me@host: eventstreams deployed|ok")

    def test_log_is_tidied_and_repeats_are_joined(self):
        def at(minute, text):
            return datetime(2026, 5, 8, 9, minute, tzinfo=timezone.utc), text
        lines = tidy_log([
            at(1, "me@c1: START - Cookbook sre.mysql.depool depool db2159"),
            at(5, "me@c1: END (PASS) - Cookbook sre.mysql.depool (exit_code=0) depool db2159"),
            at(9, "me@c1: 'Repooling db1 ([[phab:T1|T1]])', diff saved to https://x and previous config saved to /var/y"),
            at(10, "me@c1: END (FAIL) - Cookbook sre.mysql.depool (exit_code=99) depool db3")])
        self.assertEqual([text for _, text in lines], [
            "me@c1: Cookbook sre.mysql.depool depool db2159 [2 entries until 05-08 09:05]",
            "me@c1: 'Repooling db1 (T1)'",
            "me@c1: END (FAIL) - Cookbook sre.mysql.depool (exit_code=99) depool db3"])

    def test_code_change_numbers_survive_and_actions_are_joined(self):
        def at(minute, text):
            return datetime(2026, 6, 1, 14, minute, tzinfo=timezone.utc), text
        lines = tidy_log([at(50, "me@d: helmfile [eqiad] START helmfile.d/admin 'apply'."), at(52, "me@d: helmfile [eqiad] DONE helmfile.d/admin 'apply'."),
                          at(55, "me@d: Backport for [[gerrit:1295950|user_change - key by wiki (T1)]]")])
        self.assertEqual([text for _, text in lines], ["me@d: helmfile [eqiad] helmfile.d/admin 'apply'. [2 entries until 06-01 14:52]",
                                                       "me@d: Backport for change 1295950: user_change - key by wiki (T1)"])

    def test_every_change_of_level_is_told(self):
        def text(values):
            return describe_levels(summarise([(i * 60, v) for i, v in enumerate(values)]))
        self.assertEqual(text([1.0] * 60 + [5.0] * 60 + [40.0] * 60),
                         "Level: about 1 from 1970-01-01 00:00, then about 5 from 1970-01-01 01:00, then about 40 from 1970-01-01 02:00")
        self.assertIn("it began earlier", text([16.0] * 100))  # a steady problem is not called healthy
        self.assertIn("Steady", text([100.0 + i % 7 for i in range(200)]))

    def test_a_patch_is_shared_fairly_and_important_files_come_first(self):
        def part(name, lines):
            return f"diff --git a/{name} b/{name}\nindex 1..2\n--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n" + "".join(f"+line {i}\n" for i in range(lines))
        files = split_patch("Subject: x\n\n" + part("package.lock", 900) + part("tests/a.yaml", 900) + part("big.yaml", 900) + part("values.yaml", 5) + "-- \n2.4\n")
        self.assertEqual([(f["file"], f["added"]) for f in files][-1], ("values.yaml", 5))
        self.assertNotIn("2.4", files[-1]["code"])
        room = share_out(files, 5000)
        self.assertEqual(room["values.yaml"], len(files[-1]["code"]))  # small files are always complete
        self.assertEqual((room["package.lock"], room["tests/a.yaml"]), (0, 0))
        self.assertLessEqual(sum(room.values()), 5000)

    def test_moved_lines_do_not_hide_the_real_change(self):
        """From our real case: a copied library got a new version, and the first 40 lines shown were all copies, so 17 others stayed hidden."""
        def part(name, *lines):
            return f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n" + "".join(line + "\n" for line in lines)
        copied = [f"timeout: {n}s  # a long line, so that the whole change does not fit" for n in range(200)]
        patch = "Subject: x\n\n" + part("vendor/lib_1.tpl", *("-" + c for c in copied)) + part("vendor/lib_2.tpl", *("+" + c for c in copied), "+new: 1") \
            + part("values.yaml", '-  upstream_timeout: "0s"')
        files, moved = really_changed(split_patch(patch))
        self.assertEqual((moved, [f["code"] for f in files]), (200, ["", "+new: 1", '-  upstream_timeout: "0s"']))

        class Web(FakeWeb):
            def body(self, url, params):
                return base64.b64encode(patch.encode()) if url.endswith("/patch") else super().body(url, params)
        context = Context(Web(), "T427839", AS_OF, "x")
        for asked in ({"word": "timeout"}, {}):
            text = TOOLS["read_change"].run(context, TOOLS["read_change"].arguments(number=500, **asked))[0].summary
            self.assertIn('upstream_timeout: "0s"', text)
            self.assertIn("200 lines were only moved", text)
            self.assertNotIn("timeout: 17s", text)
        # From our real case: one of six files was read, and the answer did not say that there were others. The AI then called the change harmless.
        text = TOOLS["read_change"].run(context, TOOLS["read_change"].arguments(number=500, file="values.yaml"))[0].summary
        self.assertIn("About: First idea", text)
        self.assertIn("NOT SHOWN, but also changed: vendor/lib_1.tpl (+0 -200); vendor/lib_2.tpl (+201 -0)", text)

    def test_a_ticket_about_a_server(self):
        alert = ("DiskSpace\n* summary: Disk space gerrit2003:9100:/ 3.822% free\n* instance: gerrit2003:9100\n"
                 "a pasted line from cumin1003, and the year of T2024")
        self.assertEqual(ticket_servers(alert), ["gerrit2003"])
        self.assertEqual(ticket_servers("db1206 - replica lag\nseen once"), ["db1206"])
        self.assertEqual(ticket_servers("502 for a stream\nlog from cumin1003"), [])
        self.assertEqual([words_for(n) for n in ("gerrit2003", "db1206", "eventstreams")], [["gerrit2003", "gerrit"], ["db1206"], ["eventstreams"]])
        context = Context(FakeWeb(), "T427839", AS_OF, "x")
        self.assertEqual(find_candidates(context, alert)[0][0], "gerrit2003")

    def test_the_code_review_address_is_not_the_service_gerrit(self):
        self.assertFalse(names_any("me@d: Backport for [[gerrit:12|Fix x]] https://gerrit.wikimedia.org/r/12", ["gerrit"]))
        self.assertTrue(names_any("me@c1: restarted gerrit on gerrit2003", ["gerrit"]))
        self.assertTrue(names_any("me@d: Backport for [[gerrit:1289357|Fix x]]", ["1289357"]))

    def test_disks_in_memory_are_left_out(self):
        self.assertIn("tmpfs", metric_query("node_filesystem_avail_bytes", 'instance="x"', 2)[0])

    def test_a_server_whose_disk_fills_up(self):
        class Server(FakeWeb):
            def body(self, url, params):
                query = params.get("query", "")
                if "label_replace" in query:
                    found = ["node_filesystem_avail_bytes"] if "instance=~" in query else []
                    result = [{"metric": {"measurement": n, "site": "codfw"}, "value": [0, "2"]} for n in found]
                elif "query_range" in url:
                    end = int(AS_OF.timestamp())
                    def line(place, value):
                        times = range(int(params["start"]), int(params["end"]), int(params["step"]))
                        return {"metric": {"mountpoint": place} | ({"instance": "gerrit2003:9100"} if "(instance" in query else {}), "values": [[t, str(value(t))] for t in times]}
                    root = (lambda t: 1000.0) if "size" in query and "avail" not in query else (lambda t: 40.0 if end - t > 36000 else 3.8)
                    result = [line("/", root), line("/srv", lambda t: 60.0 if "avail" in query else 1000.0)]
                else:
                    return super().body(url, params)
                return json.dumps({"status": "success", "data": {"result": result}}).encode()

        context = Context(Server(), "T427839", AS_OF, "x")
        health, story, alarms = TOOLS["take_snapshot"].run(context, TOOLS["take_snapshot"].arguments(service="gerrit2003"))
        self.assertIn("Free disk space (% of the disk)\n- /", health.summary)
        self.assertIn("The alarms could not be read, so nothing is known", alarms.summary)
        self.assertIn("- /: now 3.8", health.summary)
        self.assertNotIn("times /", health.summary)
        self.assertRegex(story.summary, r"HEALTH  Free disk space in / fell from about 40 to about 3.8")
        text = TOOLS["read_metric"].run(context, TOOLS["read_metric"].arguments(
            measurement="node_filesystem_avail_bytes", label="instance", value="gerrit2003", days=2))[0].summary
        self.assertIn("% is free at the end", text)

    def test_changed_settings_come_first(self):
        code = ('-  upstream_timeout: "0s" # Do not override\n-  keep: true\n-  same: 5\n-  gone: 1\n+  same: "5"\n+  keep: false\n'
                '+  upstream_timeout: "60s"\n+  port: &p 80 # new\n-  port: 80\n+  made: {{ .Values.x }}\n-  made: 7')
        self.assertEqual(changed_settings([{"file": "values.yaml", "code": code}, {"file": "lib.js", "code": "-a = 1\n+a = 2"}]), [
            "- values.yaml: upstream_timeout: 0s -> 60s  (old comment: Do not override)", "- values.yaml: keep: true -> false"])

    def test_a_count_at_its_maximum_says_so(self):
        """From our real case: 16 of 17 copies had last crashed for lack of memory, and 'steady at 16' looked harmless.."""
        class Web(FakeWeb):
            def body(self, url, params):
                query = params.get("query", "")
                if "query_range" not in url or "(site, container)" not in query:
                    return super().body(url, params)
                full = "2300" if "increase" in query else "16"
                return json.dumps({"status": "success", "data": {"result": [
                    {"metric": {"site": "eqiad", "container": name}, "values": [[int(params["end"]), value]]}
                    for name, value in (("app", "17" if query.startswith("count") else full), ("helper", "0" if query.startswith("sum") else "20"))]}}).encode()
        text = TOOLS["read_metric"].run(Context(Web(), "T427839", AS_OF, "x"), TOOLS["read_metric"].arguments(
            measurement="kube_pod_container_status_last_terminated_reason", label="namespace", value="eventstreams", reason="OOMKilled"))[0].summary
        self.assertIn("container=app: 16 of its 17 copies, and 2,300 restarts of this container in the last day. THIS IS AT OR NEAR ITS MAXIMUM", text)
        self.assertNotIn("container=helper", text)

    def test_a_server_that_just_went_down_gets_the_right_time(self):
        """From a real case: it went down at about 15:00, and the tool said 'half reachable from 13:28'."""
        end = int(AS_OF.timestamp())
        def line(down):  # three days, one point every 259 seconds
            return summarise([(end - n * 259, 0.0 if n < down else 1.0) for n in range(999, -1, -1)])["levels"]
        for down in (4, 18, 60):
            found = line(down)
            self.assertEqual([level["average"] for level in found], [1.0, 0.0])
            self.assertEqual(found[1]["from"], datetime.fromtimestamp(end - (down - 1) * 259, timezone.utc).strftime("%Y-%m-%d %H:%M"))
        noisy = [(n, 10 + (n * 7919 % 13)) for n in range(1000)]
        self.assertEqual(len(summarise(noisy)["levels"]), 1)
        self.assertEqual(len(summarise([*noisy[:997], (997, 90), (998, 11), (999, 12)])["levels"]), 1)  # a short spike that is over

    def test_a_line_that_ends_far_from_its_average_says_so(self):
        self.assertIn("ended at 2,909", describe_levels({"levels": [{"average": 16103, "from": "x"}], "last": 2909}))
        self.assertIn("Steady", describe_levels({"levels": [{"average": 16103, "from": "x"}], "last": 15900}))

    def test_code_is_shown_as_it_was_then(self):
        def read(as_of=AS_OF, **asked):
            return TOOLS["read_file"].run(Context(FakeWeb(), "T427839", as_of, "x"), TOOLS["read_file"].arguments(**{"project": "a/b", "file": "x.py", **asked}))[0]
        found = read(word="CAPTCHA['id']")
        self.assertIn("400: req['captchaid']", found.summary)
        self.assertIn("2026-06-01 Handle the new captcha", found.summary)
        self.assertNotIn("Later change", found.summary)  # 18:00 UTC
        self.assertEqual(found.quality, "complete")
        self.assertIn("1: # v2", read(line=5).summary)
        self.assertEqual(read(word="nothing like this").quality, "empty")
        for problem, asked in (("has no file", {"file": "nope.py"}), ("did not exist yet", {"as_of": AS_OF - timedelta(days=90)})):
            with self.assertRaisesRegex(ToolError, problem):
                read(**asked)
        for bad in ("../x", "a/../../x", "/etc/x", "a?b", "a#b"):
            with self.assertRaises((ToolError, ValueError)):
                read(file=bad)

    def test_a_function_is_shown_to_its_end(self):
        """From our real case: the proof was 'return 0' in the last line, and the reader stopped 15 lines before it. The AI asked nine times."""
        body = [f"\t\t$step{n} = {n};" for n in range(40)]
        code = ["<?php", "class Hooks {", "\t/** Checks */", "\tprivate function spacingCheck( $user ) {", *body, "\t\treturn $wait * 0;", "\t}", "", "\tfunction other() {", "\t}"]

        class Web(FakeWeb):
            def body(self, url, params):
                return base64.b64encode("\n".join(code + ["\t// x"] * 300).encode()) if "/+/v" in url else super().body(url, params)

        def read(**asked):
            return TOOLS["read_file"].run(Context(Web(), "T1", AS_OF, "x"), TOOLS["read_file"].arguments(project="a/b", file="x.php", **asked))[0].summary
        found = read(word="spacingCheck")
        self.assertIn("45: \t\treturn $wait * 0;", found)
        self.assertNotIn("function other", found)
        self.assertIn("The file goes on. Line 47 and later are not shown", found)
        self.assertIn("return $wait", read(line=4))
        self.assertEqual(end_of_block(["def a():", "    x", "", "    return 1", "b = 2"], 0), 2 + 1)
        self.assertEqual(end_of_block(["x = 1", "    y"], 0), 0)

    def test_a_wrong_project_or_path_is_not_an_empty_answer(self):
        """From two real cases: three invented project names gave 'nothing found', and a right name was shown in small letters."""
        class Web(FakeWeb):
            def request(self, method, url, params=None, data=None):
                if "/projects/" in url and not url.endswith("/projects/") and "crm" in url:
                    raise httpx.HTTPStatusError("404", request=httpx.Request("GET", url), response=httpx.Response(404))
                return super().request(method, url, params, data)

            def body(self, url, params):
                if "/projects/" in url:
                    return b")]}'\n" + json.dumps({"wikimedia/old/civicrm": {"state": "READ_ONLY"}, "wikimedia/fundraising/crm/civicrm": {"state": "ACTIVE"}}).encode()
                if "CURRENT_FILES" in str(params) or params.get("o"):
                    return b")]}'\n" + json.dumps([{"revisions": {"r": {"files": {"includes/backend/Nope.php": {}, "other.php": {}}}}}]).encode()
                return b")]}'\n[]" if "/changes/" in url else super().body(url, params)
        context = Context(Web(), "T1", AS_OF, "x")

        def changes(project):
            return TOOLS["search_changes"].run(context, TOOLS["search_changes"].arguments(project=project, start="2026-05-01", end="2026-06-01", words=["x1"]))[0]
        with self.assertRaisesRegex(ToolError, "has no project 'wikimedia/civicrm'.*close: wikimedia/fundraising/crm/civicrm, wikimedia/old/civicrm"):
            changes("wikimedia/civicrm")
        self.assertIn("Changes in mediawiki/extensions/FlaggedRevs matching", changes("mediawiki/extensions/FlaggedRevs").summary)
        with self.assertRaisesRegex(ToolError, "A file with this name is at: includes/backend/Nope.php"):
            TOOLS["read_file"].run(context, TOOLS["read_file"].arguments(project="a/b", file="includes/nope.php"))

    def test_a_bug_report_gets_no_map_from_common_words(self):
        """From a real case: a bug in the code got maps of 'help' and 'edit-check'."""
        text = "Users are not promoted if the edit spacing check ran\n\n**Steps to replicate the issue:**\n\nMake an edit. Found with the help of AI"
        ranked = rank_services(text, ["help", "edit-check", "citoid"])
        self.assertEqual((ranked[0][0], clear_matches(ranked, text)), ("edit-check", []))

    def test_a_search_with_words_can_go_back_for_years(self):
        def search(start, words):
            web = FakeWeb()
            found = TOOLS["search_changes"].run(Context(web, "T427839", AS_OF, "x"), TOOLS["search_changes"].arguments(project="a/b", start=start, end="2026-06-01", words=words))[0]
            return web.calls[-1][1]["q"], found.summary
        query, text = search("2024-01-01", ["claude"])
        self.assertIn('mergedafter:"2024-01-01', query)
        self.assertIn("the word is in its message or a file name", text)
        query, text = search("2000-01-01", ["timeout"])
        self.assertIn('mergedafter:"2023-06', query)
        self.assertIn("Only the last three years", text)
        self.assertNotIn("its message or a file name", text)
        self.assertIn("Only the last 31 days", search("2026-01-01", [])[1])

    def test_a_run_that_carries_on_shows_all_its_evidence(self):
        """The first part of the evidence was found by an attempt that stopped, so the page showed a report without it."""
        store, run = open_store("memory://"), watch.Run("T427839", AS_OF, True, 20, 0.05)
        case = store.case("T427839")
        version = store.start_version(case["id"], AS_OF)
        store.save_evidence(case["id"], version["id"], Evidence(source="ticket", kind="claimed", summary="The title\n\ntext"))
        watched = watch.WatchedStore(store, run)
        for _ in range(2):
            watched.evidence(case["id"], [1])
        self.assertEqual([(e["id"], e["text"][:9]) for e in run.events if e["kind"] == "evidence"], [("E1", "The title")])

    def test_pasted_server_logs_lose_their_prefix(self):
        short = "a\nTraceback (most recent call last):\n  File x\n    go()\nError: 502\nb"
        self.assertEqual(tidy_ticket(short), short)
        self.assertEqual(tidy_ticket("It broke:\n2026-06-01T16:52:55+00:00 host prog[12]:   File x\nend"), "It broke:\n  File x\nend")

    def test_the_end_of_an_error_trace_stays(self):
        """It names the file and the line that failed. Without it, the AI said that no trace was given."""
        steps = "".join(f'  File "d:\\pwb\\step{n}.py", line {n}, in f\n    call{n}()\n    ~~~~~^^\n' for n in range(1, 11))
        text = tidy_ticket(f"It broke\nTraceback (most recent call last):\n{steps}KeyError: 'id'\nplease fix")
        for wanted in ("step10.py", "call10()", "step7.py", "KeyError: 'id'", "please fix", "the first 6 of 10 steps are left out"):
            self.assertIn(wanted, text)
        for gone in ("step6.py", "~~~"):
            self.assertNotIn(gone, text)

    def test_a_time_without_seconds_covers_the_whole_minute(self):
        self.assertEqual(time_limit("2026-06-01 18:17").second, 59)
        self.assertEqual(time_limit("2026-06-01 18:17:05").second, 5)

    def test_log_falls_back_to_archives(self):
        def page(text):
            return {"query": {"pages": [{"revisions": [{"slots": {"main": {"content": text}}}]}]}}
        replies = [page(""), {"query": {"allpages": [{"title": f"Server Admin Log/Archive {n}"} for n in (9, 10, 11)]}},
                   page("== 2025-03-20 ==\n* 01:00 a\n== 2025-03-01 ==\n* 01:00 a"),
                   page("== 2025-02-28 ==\n* 01:00 wanted\n== 2025-02-20 ==\n* 01:00 a"), page("== 2025-02-19 ==\n* 01:00 a")]

        class Wiki:
            def request(self, *_, **__):
                return FakeReply(replies.pop(0))
        start, end = datetime(2025, 2, 25, tzinfo=timezone.utc), datetime(2025, 2, 28, 8, tzinfo=timezone.utc)
        entries, complete = DeploymentLog(Wiki()).between(start, end)
        self.assertEqual([text for _, text in entries], ["wanted"])
        self.assertTrue(complete)


TASK = {"fields": {"name": "Title NOW", "description": {"raw": "Root cause: bad config"}}}
HISTORY = [
    {"id": 1, "type": "create", "dateCreated": 100, "fields": {}, "comments": []},
    {"id": 2, "type": "description", "dateCreated": 200,
     "fields": {"old": "Site is down, see T123456.", "new": "Middle edit"}, "comments": []},
    {"id": 3, "type": "description", "dateCreated": 300,
     "fields": {"old": "Middle edit", "new": "Root cause: bad config"}, "comments": []},
    {"id": 4, "type": "comment", "dateCreated": 150, "fields": {}, "comments": [
        {"version": 2, "dateCreated": 400, "removed": False, "content": {"raw": "edited"}},
        {"version": 1, "dateCreated": 150, "removed": False, "content": {"raw": "original"}},
    ]},
]


class CutoffTests(unittest.TestCase):
    def test_later_edits_are_rolled_back(self):
        view = ticket_at(TASK, HISTORY, 100)
        self.assertEqual(view["description"], "Site is down, see T123456.")
        self.assertEqual(view["comments"], [])

    def test_state_between_two_edits(self):
        view = ticket_at(TASK, HISTORY, 250)
        self.assertEqual(view["description"], "Middle edit")
        self.assertEqual([c["text"] for c in view["comments"]], ["original"])

    def test_unedited_field_uses_current_value(self):
        self.assertEqual(ticket_at(TASK, HISTORY, 100)["title"], "Title NOW")


class FakeReply:
    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


class FakeGrafana:
    def __init__(self):
        self.calls = []

    def request(self, method, url, params=None):
        self.calls.append((url, dict(params or [])))
        if url.endswith("/settings"):
            return FakeReply({"datasources": {"thanos": {"type": "prometheus", "uid": "u1"},
                                              "logs": {"type": "loki", "uid": "u2"}}})
        if "query_range" in url:
            return FakeReply({"status": "success", "data": {"result": [
                {"metric": {"pod": "a"}, "values": [[i * 60, "1" if i < 50 else "9"] for i in range(100)]}]}})
        if url.endswith("/query"):
            name = "instance" if "instance)" in params[0][1] else "measurement"
            return FakeReply({"status": "success", "data": {"result": [
                {"metric": {name: "up", "site": "eqiad", "prometheus": "k8s"}, "value": [0, "3"]}]}})
        return FakeReply({"status": "success", "data": ["my-eventstreams", "eventstreams", "other"]})


MEMORY = ("[firing] KubernetesContainerReachingMemoryLimit (Container shellbox-main-647c-{pod}:shellbox-main-app is consistently using 99.83% of its "
          "memory limit - Container shellbox-main-app in pod shellbox-constraints/shellbox-main-647c-{pod} is using it)")


class FakeAlarms:
    """Answers like the public log source: only lines inside the period and with the asked words, newest first, never more than the limit."""

    def __init__(self, *lines):
        self.lines, self.asked = lines, []

    def request(self, method, url, params=None):
        params = dict(params or [])
        if url.endswith("/settings"):
            return FakeReply({"datasources": {"Public Logs": {"type": "loki", "uid": "u2"}}})
        self.asked.append(params)
        inside = [(w, p, s, t) for w, p, s, t in self.lines if int(params["start"]) <= self.nano(w) < int(params["end"])]
        found = re.search(r"`\(\?i\)(?:\.\*)?\((.*?)\)(?:\.\*)?`", params["query"])
        if found:
            place = "instance=~" in params["query"]
            inside = [one for one in inside if re.search(found[1], one[1] if place else one[3], re.IGNORECASE)]
        inside = sorted(inside, reverse=True)[:int(params["limit"])]
        return FakeReply({"status": "success", "data": {"result": [
            {"stream": {"channel": "alert", "instance": p, "status": s}, "values": [[str(self.nano(w)), t]]} for w, p, s, t in inside]}})

    @staticmethod
    def nano(when):
        return int(when.timestamp()) * 10**9


class AlarmTest(unittest.TestCase):
    def ask(self, http, **arguments):
        return TOOLS["search_alarms"].run(Context(http, "T1", AS_OF, "x"), TOOLS["search_alarms"].arguments(**arguments))[0]

    def test_many_messages_of_one_problem_become_one_line(self):
        start = AS_OF - timedelta(hours=6)
        web = FakeAlarms(*[(start + timedelta(minutes=m), f"worker{m}.codfw.wmnet", "firing", MEMORY.format(pod=m)) for m in range(5)],
                         (start + timedelta(hours=1), "worker0.codfw.wmnet", "resolved", MEMORY.format(pod=0).replace("firing", "resolved")),
                         (start, "citoid:4003", "firing", "[firing] ProbeDown (no words here)"),
                         (AS_OF + timedelta(minutes=1), "x", "firing", MEMORY.format(pod="future")))
        found = self.ask(web, start="2026-05-30", end="2026-06-01", words=["shellbox"])
        self.assertIn("5 messages, first 06-01 12:17, last 06-01 12:21, end reported 06-01 13:17, on 5 servers", found.summary)
        self.assertEqual((found.summary.count("\n- "), found.quality), (1, "complete"))
        self.assertNotIn("future", found.summary)
        self.assertIn("ProbeDown", self.ask(web, start="2026-06-01", end="2026-06-01", words=["Citoid"]).summary)  # only the address has the word

    def test_nothing_found_is_not_the_same_as_nothing_to_read(self):
        other = FakeAlarms((AS_OF - timedelta(hours=1), "x", "firing", "[firing] Other (y)"))
        period = {"start": "2026-06-01", "end": "2026-06-01", "words": ["citoid"]}
        self.assertEqual(self.ask(other, **period).quality, "empty")
        silent = self.ask(FakeAlarms(), **period)
        self.assertEqual(silent.quality, "partial")
        self.assertIn("no lines at all for this period, so this says nothing", silent.summary)
        with self.assertRaises(ToolError):
            self.ask(other, start="2026-05-20", end="2026-06-01")

    def test_long_periods_are_read_in_pages_and_a_cut_is_admitted(self):
        web = FakeAlarms(*[(AS_OF - timedelta(minutes=m + 1), "x", "firing", f"[firing] A{m} (z)") for m in range(25)])
        with mock.patch.object(AlarmLog, "PAGE", 10):
            lines, complete = AlarmLog(web).between(AS_OF - timedelta(days=30), AS_OF)
            self.assertEqual((len(lines), complete), (25, True))
            with mock.patch.object(AlarmLog, "MOST_PAGES", 2):
                lines, complete = AlarmLog(web).between(AS_OF - timedelta(days=30), AS_OF)
        self.assertEqual((len(lines), complete), (20, False))
        self.assertTrue(all(int(p["end"]) - int(p["start"]) <= 15 * 86400 * 10**9 for p in web.asked))

    def test_the_older_alarms_are_tidied_too(self):
        """These lines are from the real log. They come from an older system, and have spaces in the name."""
        one = AS_OF - timedelta(hours=1)
        web = FakeAlarms((one, "crm2001", "firing", "[firing] Postfix SMTP (WARNING - Certificate expires in 20 days)"),
                         (one, "unknown", "firing", "[firing] NELHigh (Elevated Network Error Logging events (tcp.timed_out) #page - Too high)"),
                         (one, "cr2", "firing", "[firing] TransitBGPDown (Transit BGP session down (139.156.127.122) - ,)"))
        text = self.ask(web, start="2026-06-01", end="2026-06-01").summary
        self.assertIn("- Postfix SMTP: went off", text)
        self.assertIn("- NELHigh: THIS ONE CALLS AN ENGINEER", text)
        self.assertIn("Last text: Transit BGP session down (139.156.127.122)", text)
        self.assertNotIn("unknown", text)

    def test_words_cannot_change_the_question(self):
        web = FakeAlarms()
        self.ask(web, start="2026-06-01", end="2026-06-01", words=["a`} or {b", "x.y"])
        self.assertEqual([p["query"].count("`") for p in web.asked[:2]], [2, 2])
        self.assertIn(r"x\.y", web.asked[0]["query"])

    def test_the_map_shows_new_alarms_apart_from_usual_ones(self):
        hour = timedelta(hours=1)
        web = FakeAlarms((AS_OF - 90 * hour, "w", "firing", "[firing] SlowProbe (citoid is slow)"),
                         (AS_OF - 2 * hour, "w", "firing", "[firing] ZoteroDown (zotero is down)"),
                         *[(AS_OF - 2 * hour - timedelta(days=d), "w", "firing", "[firing] AlwaysOn (old)") for d in (0, 1, 7)])
        found, events = read_alarms(Context(web, "T1", AS_OF, "x"), "citoid", AS_OF)
        named, wide = found.summary.split("Alarms of ANY service")
        self.assertIn("SlowProbe", named)
        self.assertIn("- ZoteroDown: went off 06-01 16:17", wide)
        self.assertIn("they did then too: AlwaysOn", wide)
        self.assertEqual([(kind, text) for _, kind, text in events], [("ALARM", "SlowProbe: citoid is slow")])
        self.assertEqual(found.quality, "complete")

    def test_an_alarm_that_comes_back_all_the_time_gets_one_line(self):
        """From our real case: 'out of memory' came back 14 times, and was the best clue, but the timeline left it out without a word."""
        web = FakeAlarms(*[(AS_OF - timedelta(days=d), "w", "firing", "[firing] OomKilled (citoid was killed)") for d in range(1, 15)],
                         (AS_OF - timedelta(hours=1), "w", "firing", "[firing] CitoidDown (citoid is down)"))
        found, events = read_alarms(Context(web, "T1", AS_OF, "x"), "citoid", AS_OF)
        self.assertEqual([text for _, _, text in events if "Oom" in text], ["OomKilled, for the 14th time since 05-18 18:17: citoid was killed"])
        self.assertEqual(found.summary.count("CitoidDown"), 1)  # not again under the alarms of any service

    def test_a_ticket_older_than_the_alarm_log(self):
        """From our real case: the log no longer had the day of the ticket, and the map said 'none'."""
        found, events = read_alarms(Context(FakeAlarms(), "T1", AS_OF, "x"), "eventstreams", AS_OF)
        self.assertEqual((found.summary.count("- not known"), found.quality, events), (2, "partial", []))
        self.assertNotIn("- none", found.summary)

    def test_failed_calls_name_the_other_service(self):
        level = {"levels": [{"from": "2026-05-02 00:00", "average": 1}, {"from": "2026-05-20 07:58", "average": 8}], "points": [[0, 1]]}
        sign = {"name": "Failed calls to", "unit": "% of the calls to it", "where": {"zotero": {"month": level, "day": {"levels": level["levels"][-1:], "points": [[0, 1]]}}}}
        self.assertEqual(timeline([sign], [], [], AS_OF)[0][2], "Failed calls to zotero rose from about 1 to about 8 % of the calls to it")


class MetricsTest(unittest.TestCase):
    def test_every_request_stops_at_the_cutoff(self):
        http = FakeGrafana()
        metrics = Metrics(http, AS_OF)
        metrics.locate("eventstreams")
        metrics.available('app="eventstreams"')
        metrics.other_names('app="eventstreams"')
        metrics.read("up", days=400)
        limit = int(AS_OF.replace(tzinfo=timezone.utc).timestamp())
        timed = [p for _, p in http.calls if p]
        self.assertGreater(len(timed), 3)
        for params in timed:
            self.assertEqual(int(params.get("end") or params["time"]), limit)
            if "start" in params:
                self.assertGreaterEqual(int(params["start"]), limit - 90 * 86400)

    def test_queries_that_look_ahead_are_refused(self):
        for query in ("up offset -1h", "up offset - 5m", "up @ 1790000000", "up @ end()"):
            with self.assertRaises(SourceError):
                check_no_future(query)
        check_no_future('up{mail="a@b"} offset 1h')

    def test_finds_when_the_level_changed(self):
        facts = summarise([(i * 60, 1.0 if i < 50 else 9.0) for i in range(100)])
        self.assertEqual(facts["biggest_shift"]["at"], "1970-01-01 00:50")
        self.assertEqual(facts["biggest_shift"]["average_after"], 9.0)
        self.assertIsNone(summarise([(1, float("nan"))]))

    def test_locate_and_available(self):
        metrics = Metrics(FakeGrafana(), AS_OF)
        self.assertEqual(metrics.locate("eventstreams")["app"], ["eventstreams", "my-eventstreams"])
        found = metrics.available('{app="eventstreams"}')
        self.assertEqual(found["up"]["where"], [{"site": "eqiad", "prometheus": "k8s", "lines": 3}])

    def test_unknown_source_is_an_error(self):
        with self.assertRaises(SourceError):
            Metrics(FakeGrafana(), AS_OF).read("up", source="logs")


class GatewayTest(unittest.TestCase):
    url = "memory://"

    def setUp(self):
        self.store = open_store(self.url)
        if hasattr(self.store, "db"):
            self.store.db.execute("DROP TABLE IF EXISTS case_steps, case_evidence, case_versions, cases, raw_replies, "
                                  "checkpoints, checkpoint_blobs, checkpoint_writes, checkpoint_migrations")
        self.store.set_up()
        self.store.set_up()
        self.case = self.store.case("T427839")
        accept_any_conclusion(self)
        self.web = FakeWeb()

    def tearDown(self):
        self.store.close()

    def saved_requests(self):
        if hasattr(self.store, "db"):
            return str(self.store.db.execute("SELECT request FROM raw_replies").fetchall())
        return str([request for request, _, _ in self.store.replies.values()])

    def gateway(self, as_of=AS_OF, **options):
        version = self.store.start_version(self.case["id"], as_of)
        return Gateway(self.store, self.web, "T427839", version, "secret-token", **options)

    def test_later_edits_and_comments_stay_hidden(self):
        answer = self.gateway().call("read_ticket")
        self.assertEqual([e["id"] for e in answer["evidence"]], ["E1"])
        self.assertIn("502/503 for the stream", answer["evidence"][0]["summary"])
        self.assertNotIn("SOLVED", json.dumps(answer))

    def test_a_recheck_adds_only_what_is_new(self):
        first = self.gateway()
        first.call("read_ticket")
        self.store.finish_version(first.version["id"])
        second = self.gateway(AS_OF + timedelta(minutes=20), comments=True)
        found = second.call("read_ticket")["evidence"]
        self.assertEqual([(e["id"], e["new"]) for e in found], [("E1", False), ("E2", True)])
        self.assertEqual(found[1]["kind"], "claimed")
        self.assertEqual(second.version["number"], 2)

    def test_a_metric_comes_with_its_limit_and_its_history(self):
        gateway = self.gateway()
        found = gateway.call("read_metric", {"measurement": "container_memory_working_set_bytes", "label": "namespace", "value": "x", "days": 1})
        text = found["evidence"][0]["summary"]
        self.assertIn("the memory limit is 2,048 MB, so the last value is 93% of it", text)
        self.assertIn("The last 30 days", text)
        self.assertIn("nodejs_heap_error", gateway.call("find_service", {"name": "eventstreams"})["evidence"][0]["summary"])

    def test_a_change_can_be_searched_and_says_what_is_missing(self):
        gateway = self.gateway()
        found = gateway.call("read_change", {"number": 500, "word": "TIMEOUT"})["evidence"][0]
        self.assertIn("values.yaml: +timeout: 60s", found["summary"])
        self.assertIn("Its files: values.yaml", gateway.call("read_change", {"number": 500, "file": "other"})["message"])

    def test_the_log_says_what_did_not_match(self):
        gateway = self.gateway()
        found = gateway.call("search_deployments", {"words": ["eventstreams"], "start": "2026-06-01", "end": "2026-06-01"})
        self.assertIn("1 other entries in this period do not contain these words", found["evidence"][0]["summary"])
        found = gateway.call("search_deployments", {"start": "2026-06-01 07:30", "end": "2026-06-01 08:30"})
        self.assertIn("something else", found["evidence"][0]["summary"])

    def test_code_search_works_without_file_names(self):
        web, tried = self.web, []

        def picky(method, url, params=None, data=None):
            tried.append(dict(params or data or []).get("q", ""))
            if "file:" in tried[-1]:
                request = httpx.Request(method, url)
                raise httpx.HTTPStatusError("bad query", request=request, response=httpx.Response(400, request=request))
            return web.request(method, url, params=params, data=data)
        gateway = Gateway(self.store, mock.Mock(request=picky), "T427839", self.store.start_version(self.case["id"], AS_OF), "secret-token")
        found = gateway.call("search_changes", {"project": "operations/x", "words": ["stream"], "start": "2026-05-20", "end": "2026-06-01"})
        self.assertEqual((found["status"], len(tried)), ("ok", 2))

    def test_deployment_log_stops_at_the_time_limit(self):
        answer = self.gateway().call("search_deployments", {"words": ["eventstreams"], "start": "2026-05-05", "end": "2026-06-02"})
        text = answer["evidence"][0]["summary"]
        self.assertIn("2 found", text)
        self.assertNotIn("restarted later", text)

    def test_a_change_is_shown_as_it_was(self):
        text = self.gateway().call("read_change", {"number": 500})["evidence"][0]["summary"]
        self.assertIn("not merged at this time", text)
        self.assertIn("First idea", text)
        self.assertNotIn("outage", text)
        self.assertIn("+timeout: 60s", text)

    def test_the_agent_cannot_change_ticket_or_time(self):
        gateway = self.gateway()
        for extra in ({"ticket": "T1"}, {"as_of": "2027-01-01"}):
            self.assertEqual(gateway.call("read_ticket", extra)["status"], "refused")
        future = gateway.call("search_changes", {"project": "operations/x", "start": "2026-06-03", "end": "2026-06-04"})
        self.assertIn("in the future", future["message"])
        self.assertEqual(self.web.calls, [])

    def test_repeats_and_the_step_limit(self):
        gateway = self.gateway(max_steps=2)
        gateway.call("read_ticket")
        requests = len(self.web.calls)
        repeat = gateway.call("read_ticket")
        self.assertIn("already asked", repeat["message"])
        self.assertEqual(repeat["evidence"][0]["id"], "E1")
        self.assertEqual(len(self.web.calls), requests)
        self.assertIn("limit of 2 steps", gateway.call("read_change", {"number": 500})["message"])

    def test_a_broken_system_does_not_stop_the_run(self):
        gateway = self.gateway()
        self.web.broken = True
        self.assertIn("HTTP 503", gateway.call("read_change", {"number": 500})["message"])
        self.web.broken = False
        self.assertEqual(gateway.call("read_change", {"number": 500})["status"], "ok")

    def test_cache_is_reused_only_for_the_same_time_limit(self):
        first = self.gateway()
        first.call("read_change", {"number": 500})
        requests = len(self.web.calls)
        self.store.finish_version(first.version["id"])
        same = self.gateway()
        same.call("read_change", {"number": 500})
        self.assertEqual(len(self.web.calls), requests)
        self.store.finish_version(same.version["id"])
        self.gateway(AS_OF + timedelta(hours=4)).call("read_change", {"number": 500})
        self.assertGreater(len(self.web.calls), requests)

    def test_the_token_is_never_stored(self):
        self.gateway().call("read_ticket")
        saved = self.saved_requests()
        self.assertIn("maniphest.search", saved)
        self.assertNotIn("secret-token", saved)

    def test_one_run_at_a_time_and_tickets_do_not_mix(self):
        self.gateway().call("read_ticket")
        with self.assertRaises(AlreadyRunning):
            self.gateway()
        other = self.store.case("T447569")
        version = self.store.start_version(other["id"], AS_OF)
        saved = self.store.save_evidence(other["id"], version["id"], Evidence(source="x", summary="y"))
        self.assertEqual(saved["number"], 1)
        self.assertEqual(len(self.store.evidence(self.case["id"])), 1)

    def test_tools_can_be_swapped(self):
        """Another company would pass its own tools. Nothing else changes."""
        def hello(context, asked):
            return [Evidence(source="other company", summary=f"hello {context.ticket}")]
        gateway = self.gateway(tools={"hello": Tool("hello", "Says hello", Arguments, hello)})
        self.assertEqual(gateway.call("hello")["evidence"][0]["summary"], "hello T427839")
        self.assertEqual([t["name"] for t in gateway.describe()], ["hello"])

    def test_every_tool_describes_itself(self):
        described = self.gateway().describe()
        self.assertEqual(len(described), len(TOOLS))
        self.assertTrue(all(t["description"] and t["parameters"]["type"] == "object" for t in described))

    # The agent, with a scripted stand-in for the AI

    def run_agent(self, model, as_of=AS_OF, **options):
        return investigate(self.store, self.web, "T427839", as_of, "secret-token", model, model, say=lambda _: None, **options)

    def test_a_whole_investigation(self):
        model = FakeAI([ask_for("search_deployments", words=["eventstreams"], start="2026-05-05", end="2026-06-01"),
                        ask_for("read_change", number=500), DONE])
        version, report = self.run_agent(model)
        self.assertEqual([c["cause"] for c in report["causes"]], ["Timeout change"])
        self.assertEqual(report["evidence"], ["E1", "E2", "E3", "E4", "E5", "E6"])
        self.assertEqual(report["starter"], ["E1", "E2", "E3", "E4"])  # the ticket and the map
        self.assertEqual(report["questions"], 4)
        self.assertAlmostEqual(report["cost"], 0.005)  # 3 turns, report, check
        self.assertIsNone(self.store.running(self.case["id"]))
        self.assertNotIn("SOLVED", model.seen())
        self.assertNotIn("we found it", model.seen())

    def test_unsupported_claims_never_reach_the_report(self):
        causes = [cause("Real", "high", "E1"), cause("Made-up evidence", "high", "E99"),
                  cause("Contradicted", "high", "E1"), cause("A fourth", "low", "E1")]
        verdicts = [("supported", 1), ("supported", 2), ("contradicted", 3)]
        _, report = self.run_agent(FakeAI([DONE], causes=causes, verdicts=verdicts))
        self.assertEqual([c["cause"] for c in report["causes"]], ["Real"])
        self.assertEqual({r["cause"] for r in report["removed"]}, {"Made-up evidence", "Contradicted"})
        # It only rests on the ticket and the map, which the investigator did not find itself.
        self.assertEqual(report["causes"][0]["confidence"], "low")
        self.assertIn("no proof of its own", report["causes"][0]["reviewer_note"])
        claimed = agent.apply_review({"causes": [cause("X", "high", "E7")], "timeline": [], "findings": [], "summary": ""},
                                     {"verdicts": [{"cause_number": 1, "verdict": "supported", "reason": ""}], "wrong_moments": [], "wrong_findings": [], "summary": ""}, {"E7": "claimed"})
        self.assertEqual(claimed["causes"][0]["confidence"], "medium")  # what a person said is never enough for high

    def test_saved_reports_and_money_survive_a_restart(self):
        self.run_agent(FakeAI([DONE]))
        rows = self.store.reports("T427839")
        self.assertEqual((rows[0]["ticket"], rows[0]["number"], self.store.reports("T1")), ("T427839", 1, []))
        cost = rows[0]["report"]["cost"]
        self.assertAlmostEqual(self.store.spent(), cost)
        self.store.start_version(self.store.case("T5")["id"], AS_OF)  # broke off, so nobody knows what it cost
        self.assertAlmostEqual(self.store.spent(), cost + 0.05)

    def test_a_software_bug_needs_code_and_no_servers(self):
        bug = conclusion(kind="software bug", kind_reason="A script fails", health={"answer": "", "evidence": [], "could_not_check": "Does not apply"})
        model = FakeAI([bug, ask_for("read_file", project="pywikibot/core", file="scripts/newitem.py", word="captcha['id']"), bug])
        with mock.patch.object(agent, "MOST_REFUSALS", 3):
            _, report = investigate(self.store, self.web, "T427839", AS_OF, "x", model, model, say=lambda _: None)
        self.assertEqual((model.moves, report["kind"]), ([], "software bug"))
        self.assertIn("have not looked at any code", model.shown[1])
        self.assertIn("400: req['captchaid'] = captcha['id']", model.shown[2])

    def test_a_request_ends_at_once(self):
        model = FakeAI([conclusion(kind="request or other", kind_reason="A wish")])
        _, report = investigate(self.store, self.web, "T427839", AS_OF, "x", model, model, say=lambda _: None)
        self.assertEqual((model.moves, report["kind"]), ([], "request or other"))

    def test_the_team_knows_what_was_already_asked(self):
        model = FakeAI([ask_for("ask_grafana", question="Up?"), ask_for("read_metric", measurement="up", label="app", value="eventstreams"),
                        {"name": "report_back", "args": {"answer": "Yes", "evidence": []}}, ask_for("ask_gerrit", question="Code?"),
                        {"name": "report_back", "args": {"answer": "No", "evidence": []}}, DONE])
        investigate(self.store, self.web, "T427839", AS_OF, "x", model, model, say=lambda _: None, team=True)
        self.assertIn('read_metric {"measurement": "up"', model.shown[4])
        self.assertIn("The map of the service that is probably meant", model.shown[1])

    def test_a_team_of_specialists(self):
        """The lead asks, a specialist uses only the tools of its own system, and the evidence counts as the team's own."""
        def ask(who, question):
            return ask_for(who, question=question)
        def back(*evidence, **more):
            return {"name": "report_back", "args": {"answer": "It rose at 16:44", "evidence": list(evidence), "also_noticed": "", "not_found": "", **more}}
        own = {"answer": "The update", "evidence": ["E6"], "could_not_check": ""}
        moves = [ask("ask_grafana", "Restarts in eqiad?"), ask_for("find_service", name="eventstreams"),
                 ask_for("read_change", number=500),  # not a tool of this specialist
                 ask_for("read_metric", measurement="up", label="app", value="eventstreams"), back("E4", "E99", also_noticed="codfw is fine"),
                 ask("ask_nobody", "?"),
                 ask("ask_gerrit", "What did change 500 do?"), ask_for("read_change", number=500), back("E6"),
                 ask("ask_deployments", "What went live?"), ask_for("search_deployments", start="2026-05-20", end="2026-06-01", words=["eventstreams"]), back("E7"),
                 conclusion(mechanism=own)]
        model = FakeAI(moves)
        with mock.patch.object(agent, "MOST_REFUSALS", 3):
            _, report = investigate(self.store, self.web, "T427839", AS_OF, "x", model, model, say=lambda _: None, team=True)
        self.assertEqual(model.moves, [])  # nothing was sent back: the work of the specialists counts
        lead = model.shown[5]
        self.assertIn("The Grafana specialist answers: It rose at 16:44", lead)
        self.assertIn("Also noticed: codfw is fine", lead)
        self.assertNotIn("E99", lead)  # evidence that does not exist never reaches the lead
        self.assertIn("You have no such tool. Use one of: find_service, read_metric, search_alarms, take_snapshot", model.shown[3])
        self.assertNotIn("The map, only a starting point", model.shown[1])  # a specialist starts with the ticket and the question only
        self.assertIn("Ask one of ask_grafana, ask_gerrit, ask_deployments", model.shown[6])
        self.assertTrue({"E4", "E6", "E7"} <= set(report["evidence"]))
        self.assertAlmostEqual(report["cost"], (len(moves) + 2) * 0.001)  # the specialists are paid too

    def test_a_specialist_must_answer_in_time(self):
        endless = [ask_for("ask_grafana", question="x"), *[ask_for("read_metric", measurement=f"metric_{n}", label="app", value="x") for n in range(4)]]
        class Slow(FakeAI):
            def choose(self, messages, tools, only=None):
                if only == "report_back":
                    self.turns += 1
                    return AIMessage("", tool_calls=[{"name": "report_back", "args": {"answer": "Nothing odd", "evidence": []}, "id": "z"}]), self.price
                return super().choose(messages, tools, only)
        model = Slow(endless)
        _, report = investigate(self.store, self.web, "T427839", AS_OF, "x", model, model, say=lambda _: None, team=True)
        self.assertEqual(report["causes"][0]["cause"], "Timeout change")

    def test_a_conversation_is_kept(self):
        self.store.start_conversation({"id": "c1", "run_id": "r", "ticket": "T1"})
        self.store.add_message("c1", "you", {"text": "Why?"})
        self.store.add_message("c1", "ai", {"text": "Because", "evidence": ["E1"]}, 0.002)
        self.assertEqual([(m["number"], m["role"], m["text"]) for m in self.store.messages("c1")], [(1, "you", "Why?"), (2, "ai", "Because")])
        self.assertEqual([(c["ticket"], c["messages"], c["cost_usd"]) for c in self.store.conversations()], [("T1", 2, 0.002)])
        self.assertAlmostEqual(self.store.spent(), 0.002)
        self.store.delete_conversation("c1")
        self.assertEqual((self.store.conversation("c1"), self.store.conversations(), self.store.spent()), (None, [], 0))

    def test_the_website_table(self):
        view = {"id": "T1-5", "ticket": "T1", "title": "x", "started": 5.0, "report": {"summary": "s"}, "steps": [], "evidence": {}}
        self.store.publish(view)
        self.store.publish({**view, "title": "newer"})
        self.store.publish({**view, "id": "T2-9", "started": 9.0})
        self.assertEqual([(v["id"], v["title"], "report" in v) for v in self.store.published()], [("T2-9", "x", False), ("T1-5", "newer", False)])
        self.assertEqual((self.store.published("T1-5")["report"], self.store.published("T3")), ({"summary": "s"}, None))
        for name in ("T1-5", "T2-9"):
            self.store.unpublish(name)
        self.assertEqual(self.store.published(), [])

    def test_facts_come_first_and_must_have_evidence(self):
        _, report = self.run_agent(FakeAI([DONE]))
        self.assertEqual([f["fact"] for f in report["findings"]], ["It answers 502"])

    def test_a_name_without_measurements_is_skipped(self):
        """From two real cases: the first name that shared a word with the ticket had nothing to do with it."""
        names = [("Wikisource", 9, []), ("eventstreams", 5, []), ("etcd", 1, [])]
        def snapshot(context, asked):
            if asked.service == "Wikisource":
                return [Evidence(source="vital signs", summary="nothing is measured", quality="empty")]
            return [Evidence(source="vital signs", summary="signs of " + asked.service, quality="complete")]
        model = FakeAI([DONE])
        with mock.patch.object(agent, "find_candidates", lambda *_: names), mock.patch.object(TOOLS["take_snapshot"], "run", snapshot):
            self.run_agent(model)
        self.assertIn("signs of eventstreams", model.shown[0])
        self.assertNotIn("nothing is measured", model.shown[0])
        self.assertIn("The program chose 'eventstreams'", model.shown[0])
        self.assertIn("Other names that do: etcd", model.shown[0])

    def test_an_unproven_idea_stays_as_a_possibility(self):
        """From our real case: the checker deleted the traffic jump, which was the best clue to what filled the disk."""
        report = agent.apply_review({"causes": [cause("More traffic", "medium", "E8")], "timeline": [], "findings": [], "summary": ""}, {
            "verdicts": [{"cause_number": 1, "verdict": "unproven", "reason": "Only the timing fits"}], "wrong_moments": [], "wrong_findings": [], "summary": ""}, {"E8": "measured"})
        self.assertEqual((report["removed"], report["causes"][0]["confidence"]), ([], "low"))
        self.assertIn("Only the timing fits", report["causes"][0]["reviewer_note"])

    def test_the_agent_stops_at_its_limits(self):
        endless = [ask_for("read_change", number=n) for n in range(500, 540)]
        _, report = self.run_agent(FakeAI(endless), max_steps=4)
        self.assertLessEqual(report["questions"], 4)

    def test_the_spending_limit(self):
        model = FakeAI([ask_for("read_change", number=500)] * 30, price=0.05)
        _, report = self.run_agent(model, max_cost=0.30)
        self.assertLessEqual(report["cost"], 0.35)  # the call that passes two thirds, then the report and the check

    def test_a_stopped_run_carries_on(self):
        model = FakeAI([ask_for("read_change", number=500), agent.Stopped("by you"), DONE])
        with self.assertRaises(agent.Stopped):
            self.run_agent(model)
        requests = len(self.web.calls)
        version, report = self.run_agent(model)
        self.assertEqual(version["number"], 1)
        self.assertEqual(report["questions"], 3)
        self.assertEqual(len(self.web.calls), requests)

    def test_a_recheck_builds_on_the_earlier_report(self):
        self.run_agent(FakeAI([DONE]), comments=True)
        later = FakeAI([DONE])
        version, report = self.run_agent(later, AS_OF + timedelta(minutes=20), comments=True)
        self.assertEqual(version["number"], 2)
        self.assertEqual(report["evidence"][:4], ["E1", "E2", "E3", "E4"])
        self.assertIn("This is a re-check", later.seen())
        self.assertIn("flapping", later.seen())
        # Going back to the first moment must not see anything from the re-check.
        again = FakeAI([DONE])
        self.run_agent(again)
        self.assertNotIn("re-check", again.seen())
        self.assertNotIn("flapping", again.seen())

    def test_bad_input_from_the_ai_is_answered_not_fatal(self):
        model = FakeAI([ask_for("read_change", number="many"), ask_for("no_such_tool"), "only text, no tool", DONE])
        _, report = self.run_agent(model)
        self.assertEqual(report["questions"], 5)
        self.assertIn("Wrong input. number", model.seen())
        self.assertIn("You have no such tool", model.seen())
        self.assertIn("Answer with a tool call", model.seen())

    def test_the_map_is_never_enough(self):
        """A conclusion that only repeats the map is sent back, with what is missing. In the end it is accepted, but marked."""
        agent.MOST_REFUSALS = 3
        model = FakeAI([])
        _, report = self.run_agent(model)
        self.assertEqual(model.turns, 4)
        for missing in ("You have 0 answers of your own", "You have not looked at the metrics", "You have not looked at deployments",
                        "'mechanism' only rests on the map"):
            self.assertIn(missing, model.seen())
        self.assertIn("no proof of its own", report["causes"][0]["reviewer_note"] or "no proof of its own")

    def test_own_proof_is_accepted_at_once(self):
        agent.MOST_REFUSALS = 3
        own = {"answer": "Because", "evidence": ["E7"], "could_not_check": ""}
        model = FakeAI([ask_for("find_service", name="eventstreams"), ask_for("read_change", number=500),
                        ask_for("search_changes", project="operations/x", start="2026-05-20", end="2026-06-01"),
                        ask_for("search_deployments", start="2026-05-20", end="2026-06-01"), conclusion(mechanism=own)],
                       causes=[cause("Timeout change", "medium", "E7")])
        _, report = self.run_agent(model)
        self.assertEqual((model.turns, report["causes"][0]["confidence"]), (5, "medium"))

    def test_a_model_that_only_talks_is_stopped(self):
        model = FakeAI(["just text"] * 100, price=0)
        self.run_agent(model, max_steps=8)
        self.assertEqual(model.turns, 7)  # six more tries after the ticket and the map, and then its conclusion

    def test_a_theory_must_be_put_to_the_test(self):
        agent.MOST_REFUSALS = 1
        easy = [{"theory": "One", "status": "likely", "evidence_for": ["E1"], "evidence_against": []}]
        model = FakeAI([conclusion(theories=easy)])
        self.run_agent(model)
        self.assertIn("No theory was put to the test", model.seen())

    def test_explains_what_was_inside_a_deployment(self):
        gateway = self.gateway()
        found = gateway.call("explain_deployment", {"service": "eventstreams", "when": "2026-06-01 09:00", "project": "operations/x"})
        self.assertIn("7: set timeout", found["evidence"][0]["summary"])
        self.assertIn("No earlier deployment to the same place", found["evidence"][0]["summary"])
        self.assertIn("in the future", gateway.call("explain_deployment", {"service": "eventstreams", "when": "2026-06-01 19:00"})["message"])
        self.assertIn("The closest was at 2026-05-08", gateway.call("explain_deployment", {"service": "eventstreams", "when": "2026-05-12 09:00"})["message"])


class SpendingTest(unittest.TestCase):
    def test_only_a_person_typing_yes_can_spend(self):
        model = mock.Mock()
        with mock.patch("sys.stdin", io.StringIO("yes\n")), mock.patch("builtins.print"), self.assertRaises(SystemExit):
            agree_to_spend(model, model, 0.05)  # text sent by a program, not a person
        person = mock.Mock(isatty=lambda: True)
        for typed in ("", "no", "y"):
            with mock.patch("sys.stdin", person), mock.patch("builtins.input", return_value=typed), \
                    mock.patch("builtins.print"), self.assertRaises(SystemExit):
                agree_to_spend(model, model, 0.05)
        with mock.patch("sys.stdin", person), mock.patch("builtins.input", return_value="yes"), mock.patch("builtins.print"):
            agree_to_spend(model, model, 0.05)

    def test_flex_token_names_are_understood(self):
        tokens = count_tokens({"input_tokens": 100, "output_tokens": 50, "output_token_details": {"flex_reasoning": 30, "flex": 20},
                               "input_token_details": {"flex_cache_read": 40, "flex_cache_creation": 10, "flex": 60}})
        self.assertEqual(tokens, {"in": 100, "reused": 40, "stored": 10, "out": 50, "thinking": 30})

    def test_costs_match_a_real_bill(self):
        """Tokens and price of a real call from our first trace: $0.0047505."""
        usage = {"input_tokens": 2437, "input_token_details": {"cache_creation": 2434, "cache_read": 0}, "output_tokens": 341}
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "not-a-key"}):
            self.assertAlmostEqual(Model("openai:gpt-6.1-terra", tier="default")._cost(count_tokens(usage)), 0.0047505)
            self.assertAlmostEqual(Model()._cost(count_tokens(usage)) / 2, 0.0047505 / 20)  # flex is half price
            self.assertEqual(Model().chat.service_tier, "flex")


class TracingTest(unittest.TestCase):
    KEYS = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test", "LANGFUSE_SECRET_KEY": "sk-lf-test", "PHABRICATOR_TOKEN": "secret-token"}

    def test_off_without_keys(self):
        with mock.patch.dict(os.environ, {"LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""}):
            self.assertEqual(tracing.callbacks(), [])
            self.assertEqual(tracing.tool("x", {}, lambda: "answer"), "answer")

    def test_keys_and_emails_are_hidden(self):
        with mock.patch.dict(os.environ, self.KEYS):
            self.assertEqual(tracing.hide("secret-token from bob@example.com, me@host: deployed"),
                             "[PHABRICATOR_TOKEN] from [email], me@host: deployed")

    def test_a_run_is_one_trace(self):
        from langfuse import get_client
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        sent = InMemorySpanExporter()  # nothing leaves this computer
        model = FakeAI([ask_for("read_change", number=500), ask_for("made_up"), DONE])
        with mock.patch.dict(os.environ, self.KEYS):
            tracing.start(span_exporter=sent)
            investigate(open_store("memory://"), FakeWeb(), "T427839", AS_OF, "secret-token", model, model, say=lambda _: None)
            get_client().flush()
            spans = {s.name: s for s in sent.get_finished_spans()}
            sent.clear()
            # Langfuse allows one connection per program, so the rehearsal is checked here too.
            script, web = Rehearsal(AS_OF), FakeWeb()
            _, report = investigate(open_store("memory://"), web, "T427839", AS_OF, "secret-token", script, script, say=lambda _: None)
            tracing.stop()
        rehearsal = sent.get_finished_spans()
        self.assertEqual((report["cost"], report["questions"]), (0, 10))
        self.assertFalse([url for url, _ in web.calls if "openai" in url])
        kinds = [s.attributes.get("langfuse.observation.type") for s in rehearsal]
        self.assertEqual((kinds.count("generation"), kinds.count("tool")), (12, 10))
        self.assertIn("rehearsal-no-ai", [s.attributes.get("langfuse.observation.model.name") for s in rehearsal])
        self.assertEqual(len({s.context.trace_id for s in spans.values()}), 1)
        self.assertIsNone(spans[tracing.RUN_NAME].parent)
        self.assertEqual({s.attributes["session.id"] for s in spans.values()}, {"T427839"})
        self.assertIn("checked", spans[tracing.RUN_NAME].attributes["langfuse.observation.output"])
        for name in ("read_ticket", "read_change", "unknown-tool"):
            self.assertEqual(spans[name].attributes["langfuse.observation.type"], "tool")


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "TEST_DATABASE_URL is not set")
class GatewayOnPostgresTest(GatewayTest):
    url = os.environ.get("TEST_DATABASE_URL")


if __name__ == "__main__":
    unittest.main()
