"""The case file: everything about one ticket. To change database, change only this file.

open_store(url) picks the storage from DATABASE_URL:
  postgresql://...   Neon, or any other Postgres
  memory://          nothing is kept, for tests and quick trials

To add another database, write a class with the same methods as MemoryStore and add it
to open_store. The rest of the project never sees SQL.
"""
import json
import zlib
from contextlib import contextmanager
from datetime import datetime, timezone

import psycopg
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


class AlreadyRunning(RuntimeError):
    pass


def open_store(url):
    if url.startswith("memory://"):
        return MemoryStore()
    if url.startswith(("postgresql://", "postgres://")):
        return PostgresStore(url)
    raise ValueError("DATABASE_URL must start with postgresql:// or memory://")


def plain(value):
    return json.loads(json.dumps(value, default=str))


class MemoryStore:
    """The simplest storage, and the list of methods every storage must have."""
    lasts = False  # everything is gone when the program ends


    def __init__(self):
        self.cases, self.versions_, self.steps_, self.evidence_, self.replies = {}, [], [], [], {}
        self.published_, self.conversations_ = {}, {}
        self.progress = InMemorySaver()

    def set_up(self):
        """Creates the tables, if the storage needs any."""

    def close(self):
        pass

    # Cases and versions: one case per ticket, one version per run or re-check

    def case(self, ticket):
        return self.cases.setdefault(ticket, {"id": len(self.cases) + 1, "ticket": ticket})

    def running(self, case_id):
        return next((v for v in self.versions_ if v["case_id"] == case_id and v["status"] == "running"), None)

    def start_version(self, case_id, as_of):
        if self.running(case_id):
            raise AlreadyRunning("This ticket already has a run in progress")
        number = 1 + sum(v["case_id"] == case_id for v in self.versions_)
        version = {"id": len(self.versions_) + 1, "case_id": case_id, "number": number, "as_of": as_of,
                   "status": "running", "report": None}
        self.versions_.append(version)
        return version

    def finish_version(self, version_id, status="finished", report=None):
        self.versions_[version_id - 1].update(status=status, report=plain(report))

    def report_before(self, case_id, as_of):
        """The latest report written for an earlier moment, which a re-check builds on."""
        earlier = [v for v in self.versions_ if v["case_id"] == case_id and v["report"] and v["as_of"] < as_of]
        return max(earlier, key=lambda v: (v["as_of"], v["number"]))["report"] if earlier else None

    def reports(self, ticket=None):
        """Finished reports, newest first, of one ticket or of all."""
        names = {c["id"]: c["ticket"] for c in self.cases.values()}
        rows = [{**v, "ticket": names[v["case_id"]]} for v in reversed(self.versions_) if v["report"]]
        return [r for r in rows if ticket in (None, r["ticket"])][:50]

    def publish(self, view):
        """Puts one investigation on the website. The same one again replaces it."""
        self.published_[view["id"]] = plain(view)

    def published(self, view_id=None):
        """One investigation with everything in it, or None. Without an ID: all of them, newest first, without the big parts."""
        if view_id:
            return self.published_.get(view_id)
        small = [{k: v for k, v in view.items() if k not in ("report", "steps", "evidence")} for view in self.published_.values()]
        return sorted(small, key=lambda view: -view["started"])[:200]

    def unpublish(self, view_id):
        self.published_.pop(view_id, None)

    # Conversations about an investigation. Everything that was said stays here

    def start_conversation(self, row):
        self.conversations_[row["id"]] = {**plain(row), "messages": []}

    def conversation(self, conversation_id):
        found = self.conversations_.get(conversation_id)
        return {k: v for k, v in found.items() if k != "messages"} if found else None

    def conversations(self):
        """All of them, newest first, with the number of messages and what they cost."""
        return [{**self.conversation(i), "messages": len(c["messages"]), "cost_usd": round(sum(m["cost"] for m in c["messages"]), 6)}
                for i, c in reversed(self.conversations_.items())][:200]

    def add_message(self, conversation_id, role, body, cost=0.0):
        said = self.conversations_[conversation_id]["messages"]
        said.append({"number": len(said) + 1, "role": role, "cost": cost, **plain(body)})

    def messages(self, conversation_id):
        return [dict(m) for m in self.conversations_[conversation_id]["messages"]]

    def delete_conversation(self, conversation_id):
        self.conversations_.pop(conversation_id, None)

    def spent(self):
        """What all runs cost. A run without a report did not tell, so it counts as 5 cents, the usual limit."""
        return sum((v["report"] or {}).get("cost", 0.05) for v in self.versions_ if v["report"] or v["status"] != "finished") \
            + sum(m["cost"] for c in self.conversations_.values() for m in c["messages"])

    def checkpoints(self):
        """Where LangGraph saves the agent's progress, so a stopped run can carry on."""
        return self.progress

    # Steps: every tool call

    def save_step(self, version_id, tool, arguments, status, seconds, message=None, evidence=()):
        self.steps_.append({"version_id": version_id, "number": len(self.steps(version_id)) + 1, "tool": tool,
                            "arguments": plain(arguments), "status": status, "message": message,
                            "evidence": list(evidence), "seconds": seconds})

    def steps(self, version_id):
        return [s for s in self.steps_ if s["version_id"] == version_id]

    # Evidence: every fact, saved once and numbered within its case

    def save_evidence(self, case_id, version_id, item):
        known = self.evidence(case_id)
        row = next((e for e in known if e["fingerprint"] == item.fingerprint), None)
        if not row:
            row = {"case_id": case_id, "number": len(known) + 1, "version_id": version_id,
                   "fingerprint": item.fingerprint, **item.model_dump()}
            self.evidence_.append(row)
        return row

    def evidence(self, case_id, numbers=None):
        return [e for e in self.evidence_ if e["case_id"] == case_id and (numbers is None or e["number"] in numbers)]

    # Raw replies, which are also the cache

    def cached(self, key):
        _, body, expires_at = self.replies.get(key, (None, None, None))
        return None if expires_at and expires_at < datetime.now(timezone.utc) else body

    def keep_reply(self, key, request, body, expires_at):
        self.replies[key] = (plain(request), body, expires_at)


SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ticket      TEXT NOT NULL UNIQUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS case_versions (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    case_id      BIGINT NOT NULL REFERENCES cases,
    number       INT NOT NULL,
    as_of        TIMESTAMPTZ NOT NULL,
    status       TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'finished', 'failed')),
    report       JSONB,
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ,
    UNIQUE (case_id, number)
);
-- Only one run at a time for each ticket, enforced by the database itself.
CREATE UNIQUE INDEX IF NOT EXISTS one_running_case_version ON case_versions (case_id) WHERE status = 'running';
CREATE TABLE IF NOT EXISTS case_steps (
    version_id  BIGINT NOT NULL REFERENCES case_versions,
    number      INT NOT NULL,
    tool        TEXT NOT NULL,
    arguments   JSONB NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('ok', 'refused', 'failed')),
    message     TEXT,
    evidence    TEXT[] NOT NULL,
    seconds     REAL NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (version_id, number)
);
CREATE TABLE IF NOT EXISTS case_evidence (
    case_id      BIGINT NOT NULL REFERENCES cases,
    number       INT NOT NULL,
    version_id   BIGINT NOT NULL REFERENCES case_versions,
    fingerprint  TEXT NOT NULL,
    source       TEXT NOT NULL,
    kind         TEXT NOT NULL,
    quality      TEXT NOT NULL,
    happened_at  TIMESTAMPTZ,
    summary      TEXT NOT NULL,
    data         JSONB NOT NULL,
    link         TEXT,
    PRIMARY KEY (case_id, number),
    UNIQUE (case_id, fingerprint)
);
CREATE TABLE IF NOT EXISTS raw_replies (
    key         TEXT PRIMARY KEY,
    request     JSONB NOT NULL,
    body        BYTEA NOT NULL,
    fetched_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at  TIMESTAMPTZ
);
-- What the website shows. Nothing gets here by itself: a person puts it there.
CREATE TABLE IF NOT EXISTS published (
    id       TEXT PRIMARY KEY,
    started  DOUBLE PRECISION NOT NULL,
    view     JSONB NOT NULL
);
-- Everything that was said about an investigation.
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    about       JSONB NOT NULL,
    started_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS messages (
    conversation_id  TEXT NOT NULL REFERENCES conversations ON DELETE CASCADE,
    number           INT NOT NULL,
    role             TEXT NOT NULL CHECK (role IN ('you', 'ai', 'request', 'tool')),
    body             JSONB NOT NULL,
    cost             DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (conversation_id, number)
);
-- Raw replies of Wikimedia only save time when a run carries on. They are big, so they do not stay.
DELETE FROM raw_replies WHERE fetched_at < now() - interval '2 days';
"""


class PostgresStore:
    lasts = True

    def __init__(self, url):
        def connect():
            # Neon's pooled address does not support prepared statements.
            return psycopg.connect(url, autocommit=True, row_factory=dict_row, prepare_threshold=None)
        self.db = connect()
        # LangGraph saves progress in the background, so it needs a connection of its own.
        self.progress = PostgresSaver(connect())

    def set_up(self):
        self.db.execute(SCHEMA)
        self.progress.setup()

    def checkpoints(self):
        return self.progress

    def close(self):
        self.progress.conn.close()
        self.db.close()

    def _one(self, sql, *values):
        return self.db.execute(sql, values).fetchone()

    @contextmanager
    def _locked(self, table, row_id):
        """Numbers such as E1, E2 stay in order even if two programs write at once."""
        with self.db.transaction():
            self.db.execute(f"SELECT 1 FROM {table} WHERE id = %s FOR UPDATE", (row_id,))
            yield

    def case(self, ticket):
        self.db.execute("INSERT INTO cases (ticket) VALUES (%s) ON CONFLICT DO NOTHING", (ticket,))
        return self._one("SELECT * FROM cases WHERE ticket = %s", ticket)

    def running(self, case_id):
        return self._one("SELECT * FROM case_versions WHERE case_id = %s AND status = 'running'", case_id)

    def start_version(self, case_id, as_of):
        try:
            with self._locked("cases", case_id):
                return self._one(
                    """INSERT INTO case_versions (case_id, number, as_of)
                       SELECT %s, COALESCE(MAX(number), 0) + 1, %s FROM case_versions WHERE case_id = %s RETURNING *""",
                    case_id, as_of, case_id)
        except psycopg.errors.UniqueViolation as error:
            raise AlreadyRunning("This ticket already has a run in progress") from error

    def finish_version(self, version_id, status="finished", report=None):
        self.db.execute("UPDATE case_versions SET status = %s, report = %s, finished_at = now() WHERE id = %s",
                        (status, Jsonb(plain(report)) if report is not None else None, version_id))

    def report_before(self, case_id, as_of):
        row = self._one("""SELECT report FROM case_versions WHERE case_id = %s AND report IS NOT NULL AND as_of < %s
                           ORDER BY as_of DESC, number DESC LIMIT 1""", case_id, as_of)
        return row["report"] if row else None

    def reports(self, ticket=None):
        return self.db.execute("""SELECT c.ticket, v.number, v.as_of, v.status, v.report FROM case_versions v JOIN cases c ON c.id = v.case_id
                                  WHERE v.report IS NOT NULL AND (%s::text IS NULL OR c.ticket = %s) ORDER BY v.started_at DESC, v.id DESC LIMIT 50""",
                               (ticket, ticket)).fetchall()

    def publish(self, view):
        view = plain(view)
        self.db.execute("""INSERT INTO published (id, started, view) VALUES (%s, %s, %s)
                           ON CONFLICT (id) DO UPDATE SET view = EXCLUDED.view""", (view["id"], view["started"], Jsonb(view)))

    def published(self, view_id=None):
        if view_id:
            row = self._one("SELECT view FROM published WHERE id = %s", view_id)
            return row["view"] if row else None
        rows = self.db.execute("SELECT view - 'report' - 'steps' - 'evidence' AS view FROM published ORDER BY started DESC LIMIT 200").fetchall()
        return [row["view"] for row in rows]

    def unpublish(self, view_id):
        self.db.execute("DELETE FROM published WHERE id = %s", (view_id,))

    def start_conversation(self, row):
        self.db.execute("INSERT INTO conversations (id, about) VALUES (%s, %s)", (row["id"], Jsonb(plain(row))))

    def conversation(self, conversation_id):
        row = self._one("SELECT about FROM conversations WHERE id = %s", conversation_id)
        return row["about"] if row else None

    def conversations(self):
        rows = self.db.execute("""SELECT c.about, count(m.number) AS messages, COALESCE(SUM(m.cost), 0)::float AS cost_usd FROM conversations c
                                  LEFT JOIN messages m ON m.conversation_id = c.id GROUP BY c.id ORDER BY c.started_at DESC LIMIT 200""").fetchall()
        return [{**r["about"], "messages": r["messages"], "cost_usd": round(r["cost_usd"], 6)} for r in rows]

    def add_message(self, conversation_id, role, body, cost=0.0):
        with self._locked("conversations", conversation_id):
            self.db.execute("""INSERT INTO messages (conversation_id, number, role, body, cost)
                               SELECT %s, COALESCE(MAX(number), 0) + 1, %s, %s, %s FROM messages WHERE conversation_id = %s""",
                            (conversation_id, role, Jsonb(plain(body)), cost, conversation_id))

    def messages(self, conversation_id):
        rows = self.db.execute("SELECT number, role, body, cost FROM messages WHERE conversation_id = %s ORDER BY number", (conversation_id,)).fetchall()
        return [{"number": r["number"], "role": r["role"], "cost": r["cost"], **r["body"]} for r in rows]

    def delete_conversation(self, conversation_id):
        self.db.execute("DELETE FROM conversations WHERE id = %s", (conversation_id,))

    def spent(self):
        return float(self._one("""SELECT COALESCE(SUM(COALESCE((report->>'cost')::float, 0.05)), 0) AS total FROM case_versions
                                  WHERE report IS NOT NULL OR status <> 'finished'""")["total"]) \
            + float(self._one("SELECT COALESCE(SUM(cost), 0) AS total FROM messages")["total"])

    def save_step(self, version_id, tool, arguments, status, seconds, message=None, evidence=()):
        with self._locked("case_versions", version_id):
            self.db.execute(
                """INSERT INTO case_steps (version_id, number, tool, arguments, status, message, evidence, seconds)
                   SELECT %s, COALESCE(MAX(number), 0) + 1, %s, %s, %s, %s, %s, %s FROM case_steps WHERE version_id = %s""",
                (version_id, tool, Jsonb(plain(arguments)), status, message, list(evidence), seconds, version_id))

    def steps(self, version_id):
        return self.db.execute("SELECT * FROM case_steps WHERE version_id = %s ORDER BY number", (version_id,)).fetchall()

    def save_evidence(self, case_id, version_id, item):
        with self._locked("cases", case_id):
            return self._one("SELECT * FROM case_evidence WHERE case_id = %s AND fingerprint = %s",
                             case_id, item.fingerprint) or self._one(
                """INSERT INTO case_evidence (case_id, number, version_id, fingerprint, source, kind, quality,
                                              happened_at, summary, data, link)
                   SELECT %s, COALESCE(MAX(number), 0) + 1, %s, %s, %s, %s, %s, %s, %s, %s, %s
                   FROM case_evidence WHERE case_id = %s RETURNING *""",
                case_id, version_id, item.fingerprint, item.source, item.kind, item.quality, item.happened_at,
                item.summary, Jsonb(plain(item.data)), item.link, case_id)

    def evidence(self, case_id, numbers=None):
        return self.db.execute(
            """SELECT * FROM case_evidence WHERE case_id = %s AND (%s::int[] IS NULL OR number = ANY(%s::int[]))
               ORDER BY number""", (case_id, numbers, numbers)).fetchall()

    def cached(self, key):
        row = self._one("SELECT body FROM raw_replies WHERE key = %s AND (expires_at IS NULL OR expires_at > now())", key)
        return zlib.decompress(row["body"]) if row else None

    def keep_reply(self, key, request, body, expires_at):
        self.db.execute(
            """INSERT INTO raw_replies (key, request, body, expires_at) VALUES (%s, %s, %s, %s)
               ON CONFLICT (key) DO UPDATE SET body = EXCLUDED.body, fetched_at = now(), expires_at = EXCLUDED.expires_at""",
            (key, Jsonb(plain(request)), zlib.compress(body), expires_at))
