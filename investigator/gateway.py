"""The guard. Every tool call is checked, limited, cached and saved here.

The agent supplies a tool name and its arguments, nothing else. The ticket and the time
limit are fixed when a run starts. The gateway does not know which AI model is asking,
which database is used or what the tools do, so any of those can change on its own.
"""
import hashlib
import json
import time
from datetime import datetime, timedelta, timezone

import httpx
from pydantic import ValidationError

from .sources import BudgetExceeded
from .tools import TOOLS, Context, ToolError

SECRET_FIELDS = {"api.token"}


class Reply:
    def __init__(self, content):
        self.content, self.text = content, content.decode("utf-8", "replace")

    def json(self):
        return json.loads(self.content)


class CachedHttp:
    """The time limit is part of the key, so a replay never sees a reply from a later moment."""

    def __init__(self, http, store, as_of):
        self.http, self.store, self.as_of = http, store, as_of
        self.fetched = self.from_cache = 0

    def request(self, method, url, params=None, data=None):
        def public(fields):
            pairs = fields.items() if isinstance(fields, dict) else (fields or [])
            return sorted([str(k), str(v)] for k, v in pairs if k not in SECRET_FIELDS)

        request = {"method": method, "url": url, "params": public(params), "data": public(data),
                   "as_of": self.as_of.isoformat()}
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        body = self.store.cached(key)
        if body is not None:
            self.from_cache += 1
            return Reply(body)
        body = self.http.request(method, url, params=params, data=data).content
        self.fetched += 1
        now = datetime.now(timezone.utc)
        # The recent past can still change, so keep it for two minutes. Never keep an error.
        expires_at = now + timedelta(minutes=2) if now - self.as_of < timedelta(hours=1) else None
        if b'"error_code":"' not in body[:400]:
            self.store.keep_reply(key, request, body, expires_at)
        return Reply(body)


class Gateway:
    def __init__(self, store, http, ticket, version, phabricator_token, max_steps=20, tools=TOOLS, comments=False):
        self.store, self.version, self.max_steps, self.tools = store, version, max_steps, tools
        as_of = version["as_of"].astimezone(timezone.utc)
        self.http = CachedHttp(http, store, as_of)
        self.context = Context(self.http, ticket, as_of, phabricator_token, comments=comments)

    def describe(self, names=None):
        """The tools in the standard form that AI models and MCP both understand. All of them, or only these."""
        return [{"name": t.name, "description": t.purpose, "parameters": t.arguments.model_json_schema()}
                for t in self.tools.values() if names is None or t.name in names]

    def call(self, name, arguments=None, allowed=None):
        """Always returns an answer. A failure is something to report, never a crash.
        allowed: the tools that whoever is asking may use, or None for all."""
        started, arguments = time.monotonic(), arguments or {}
        status, message, rows = self._run(name, arguments, allowed)
        if status != "over":
            self.store.save_step(self.version["id"], name, arguments, status, time.monotonic() - started, message,
                                 [f"E{r['number']}" for r in rows])
        return {"tool": name, "status": "refused" if status == "over" else status, "message": message,
                "evidence": [self._public(r) for r in rows]}

    def _run(self, name, arguments, allowed):
        steps = self.store.steps(self.version["id"])
        if len(steps) >= self.max_steps:
            return "over", f"The limit of {self.max_steps} steps is used up. Write the report now.", []
        usable = [t for t in self.tools if allowed is None or t in allowed]
        if name not in usable:
            return "refused", f"You have no such tool. Use one of: {', '.join(usable)}", []
        try:
            asked = self.tools[name].arguments.model_validate(arguments)
        except ValidationError as error:
            problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in error.errors())
            return "refused", f"Wrong input. {problems}", []

        for step in steps:
            if step["status"] == "ok" and step["tool"] == name and self._same(name, step["arguments"], asked):
                rows = self.store.evidence(self.version["case_id"], [int(e[1:]) for e in step["evidence"]])
                return "refused", f"You already asked this in step {step['number']}. Same answer below.", rows
        try:
            found = self.tools[name].run(self.context, asked)
        except ToolError as error:
            return "refused", str(error), []
        except BudgetExceeded:
            return "failed", "Could not check: this run has used all its web requests.", []
        except httpx.HTTPStatusError as error:
            return "failed", f"Could not check: the system answered HTTP {error.response.status_code}.", []
        except Exception as error:
            return "failed", f"Could not check: {type(error).__name__}: {str(error)[:300]}", []
        return "ok", None, [self.store.save_evidence(self.version["case_id"], self.version["id"], e) for e in found]

    def _same(self, name, earlier, asked):
        return self.tools[name].arguments.model_validate(earlier) == asked

    def _public(self, row):
        when = row["happened_at"]
        return {"id": f"E{row['number']}", "source": row["source"], "kind": row["kind"], "quality": row["quality"],
                "happened_at": f"{when.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC" if when else None,
                "new": row["version_id"] == self.version["id"], "summary": row["summary"], "link": row["link"]}
