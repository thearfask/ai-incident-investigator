"""Everything that talks to Wikimedia. To investigate another company, replace this file.

Each class reads one system and returns plain data. None of them knows about the agent,
the database or the time limit's meaning: they are simply told when to stop reading.
"""
import base64
import json
import re
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import httpx

# What each system can answer. The agent reads this to decide where to look.
# ---------------------------------------------------------------- Web requests

RETRY_STATUS = {429, 500, 502, 503, 504}


class BudgetExceeded(RuntimeError):
    pass


class HttpClient:
    def __init__(self, user_agent, max_requests=250, min_interval=1.0, timeout=60, retries=3):
        self._client = httpx.Client(
            headers={"User-Agent": user_agent}, timeout=timeout, follow_redirects=True
        )
        self.max_requests = max_requests
        self.min_interval = min_interval
        self.retries = retries
        self.requests_made = 0
        self._last_request = 0.0

    def request(self, method, url, params=None, data=None):
        for attempt in range(self.retries + 1):
            if self.requests_made >= self.max_requests:
                raise BudgetExceeded(f"Request budget of {self.max_requests} is used up")

            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)

            self.requests_made += 1
            self._last_request = time.monotonic()
            try:
                response = self._client.request(method, url, params=params, data=data)
            except httpx.TransportError:
                if attempt == self.retries:
                    raise
                time.sleep(2**attempt)
                continue

            if response.status_code in RETRY_STATUS and attempt < self.retries:
                retry_after = response.headers.get("Retry-After", "")
                delay = int(retry_after) if retry_after.isdigit() else 2**attempt
                time.sleep(min(delay, 60))
                continue

            response.raise_for_status()
            return response

    def close(self):
        self._client.close()


class SourceError(RuntimeError):
    pass


# ---------------------------------------------------------------- Tickets

PHABRICATOR = "https://phabricator.wikimedia.org"


def field_at(transactions, name, current, as_of_epoch):
    """The value before the first edit made after the cutoff, or today's value."""
    later = [
        t for t in transactions if t.get("type") == name and t["dateCreated"] > as_of_epoch
    ]
    if not later:
        return current
    first_edit = min(later, key=lambda t: (t["dateCreated"], t["id"]))
    return (first_edit.get("fields") or {}).get("old") or ""


def comments_at(transactions, as_of_epoch):
    visible = []
    for transaction in transactions:
        versions = [
            c
            for c in transaction.get("comments") or []
            if c["dateCreated"] <= as_of_epoch and transaction["dateCreated"] <= as_of_epoch
        ]
        if versions:
            latest = max(versions, key=lambda c: c["version"])
            if not latest.get("removed"):
                visible.append(
                    {"at": transaction["dateCreated"], "text": latest["content"]["raw"]}
                )
    return sorted(visible, key=lambda c: c["at"])


def ticket_at(task, transactions, as_of_epoch):
    fields = task["fields"]
    return {
        "title": field_at(transactions, "title", fields["name"], as_of_epoch),
        "description": field_at(
            transactions, "description", fields["description"]["raw"], as_of_epoch
        ),
        "comments": comments_at(transactions, as_of_epoch),
    }


class Phabricator:
    def __init__(self, http, token):
        self.http, self.token = http, token

    def _call(self, method, params):
        reply = self.http.request("POST", f"{PHABRICATOR}/api/{method}", data={**params, "api.token": self.token})
        body = reply.json()
        if body.get("error_code"):
            raise SourceError(f"{method}: {body['error_code']} {body.get('error_info')}")
        return body["result"]

    def ticket(self, ticket_id):
        found = self._call("maniphest.search", {"constraints[ids][0]": ticket_id[1:]})["data"]
        if not found:
            raise SourceError(f"{ticket_id} was not found, or is not public")
        return found[0]

    def history(self, ticket_id, max_pages=10):
        rows, after = [], None
        for _ in range(max_pages):
            params = {"objectIdentifier": ticket_id, "limit": "100"}
            if after:
                params["after"] = str(after)
            result = self._call("transaction.search", params)
            rows.extend(result["data"])
            after = (result.get("cursor") or {}).get("after")
            if not after:
                return rows
        raise SourceError(f"{ticket_id} has more than {max_pages} pages of history")


# ---------------------------------------------------------------- Code changes

GERRIT = "https://gerrit.wikimedia.org/r"
GITILES = "https://gerrit.wikimedia.org/g"  # the files themselves, at any moment


def gerrit_time(text):
    return datetime.fromisoformat(text[:19]).replace(tzinfo=timezone.utc) if text else None


class Gerrit:
    def __init__(self, http):
        self.http = http

    def _get(self, path, params=None):
        # Gerrit puts )]}' before its JSON as a security measure.
        return json.loads(self.http.request("GET", f"{GERRIT}/changes/{path}", params=params).text.removeprefix(")]}'"))

    def merged(self, project, start, end, words=()):
        """Changes merged in the period. Returns (rows, whether that is all of them)."""
        query = (f'project:{project} status:merged mergedafter:"{start:%Y-%m-%d %H:%M:%S}" '
                 f'mergedbefore:"{end:%Y-%m-%d %H:%M:%S}"')
        safe = [w for w in (re.sub(r'["\\{}()]', " ", w).strip() for w in words) if w]
        by_message = [f'message:"{w}"' for w in safe]
        by_file = [f"file:^.*{re.escape(w)}.*" for w in safe if re.fullmatch(r"[\w.-]+", w)]

        def search(words):
            return self._get("", [("q", query + (f" ({' OR '.join(words)})" if words else "")), ("n", "100")])
        try:
            rows = search(by_message + by_file)
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 400 or not by_file:
                raise
            rows = search(by_message)  # this Gerrit does not accept a search by file name
        return rows, not (rows and rows[-1].get("_more_changes"))

    def has_project(self, name):
        try:
            self.http.request("GET", f"{GERRIT}/projects/{quote(name, safe='')}")
            return True
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                return False
            raise

    def projects(self, part, most=40):
        """Names of projects that contain this text, those still in use first. Big and small letters do not matter."""
        reply = self.http.request("GET", f"{GERRIT}/projects/", params={"m": part, "n": str(most)})
        found = json.loads(reply.text.removeprefix(")]}'"))
        return sorted(found, key=lambda name: (found[name].get("state") != "ACTIVE", len(name)))

    def paths(self, project, name, before):
        """Where a file with this name lives in the project, going by the latest changes that touched it."""
        query = f'project:{project} status:merged mergedbefore:"{before:%Y-%m-%d %H:%M:%S}" file:"^(.*/)?{re.escape(name)}"'
        rows = self._get("", [("q", query), ("n", "10"), ("o", "CURRENT_REVISION"), ("o", "CURRENT_FILES")])
        found = [path for row in rows for revision in row.get("revisions", {}).values() for path in revision.get("files", {})]
        return list(dict.fromkeys(path for path in found if path.rsplit("/", 1)[-1].lower() == name.lower()))

    def change(self, number):
        return self._get(str(number), [("o", "ALL_REVISIONS"), ("o", "ALL_COMMITS")])

    def file_history(self, project, path):
        """The latest 100 changes of one file, newest first: [(time, id of the version, title)]."""
        reply = self.http.request("GET", f"{GITILES}/{project}/+log/HEAD/{quote(path)}", params={"format": "JSON", "n": "100"})
        return [(parsedate_to_datetime(c["committer"]["time"]).astimezone(timezone.utc), c["commit"], c["message"].split("\n")[0])
                for c in json.loads(reply.text.removeprefix(")]}'"))["log"]]

    def file(self, project, path, version):
        reply = self.http.request("GET", f"{GITILES}/{project}/+/{version}/{quote(path)}", params={"format": "TEXT"})
        return base64.b64decode(reply.content).decode("utf-8", "replace")

    def patch(self, number, revision):
        reply = self.http.request("GET", f"{GERRIT}/changes/{number}/revisions/{revision}/patch")
        return base64.b64decode(reply.content).decode("utf-8", "replace")


# ---------------------------------------------------------------- Deployment log

WIKITECH = "https://wikitech.wikimedia.org/w/api.php"
LOG_TITLE = "Server Admin Log"
LOG_DAY = re.compile(r"^==\s*(\d{4}-\d{2}-\d{2})\s*==\s*$", re.MULTILINE)
LOG_LINE = re.compile(r"^\*\s+(\d{2}:\d{2})\s+(.*)$")


def log_entries(wiki_text):
    """The log is a wiki page: a date heading, then '* 08:24 user@host: message'."""
    day = None
    for line in wiki_text.split("\n"):
        heading = LOG_DAY.match(line)
        if heading:
            day = heading.group(1)
            continue
        line = re.sub(r"\{\{safesubst:SAL entry\|1=(.*)\}\}\s*$", r"\1", line).replace("{{!}}", "|")
        entry = LOG_LINE.match(line)
        if day and entry:
            yield datetime.fromisoformat(f"{day}T{entry.group(1)}:00+00:00"), entry.group(2).strip()


class DeploymentLog:
    """Read through the wiki. The live page as it stood at the end of the period comes first.
    Old days are moved to archive pages, so those are used if the live page is not enough."""

    def __init__(self, http):
        self.http = http

    def _query(self, params):
        params = {"action": "query", "format": "json", "formatversion": "2", **params}
        body = self.http.request("GET", WIKITECH, params=params).json()
        if "error" in body:
            raise SourceError(f"Wikitech: {body['error'].get('info')}")
        return body["query"]

    def _page(self, title, as_of=None):
        params = {"prop": "revisions", "titles": title, "rvlimit": "1", "rvprop": "ids|timestamp|content", "rvslots": "main"}
        if as_of:
            params["rvstart"] = as_of.strftime("%Y-%m-%dT%H:%M:%SZ")
        revisions = self._query(params)["pages"][0].get("revisions")
        return revisions[0]["slots"]["main"]["content"] if revisions else ""

    def _archives(self):
        pages = self._query({"list": "allpages", "apprefix": f"{LOG_TITLE}/Archive", "aplimit": "500"})["allpages"]
        numbered = [(int(m.group(1)), p["title"]) for p in pages if (m := re.search(r"Archive (\d+)$", p["title"]))]
        return [title for _, title in sorted(numbered, reverse=True)]

    def between(self, start, end, max_archives=60):
        """Returns (entries, whether the whole period could be read)."""
        first, last = f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"
        pages, covered = [], []

        def result(complete):
            # The wiki lists the newest first. Within one minute, keep that order too, turned round.
            place = {}
            for page in pages:
                for position, entry in enumerate(log_entries(page)):
                    if start <= entry[0] <= end:
                        place.setdefault(entry, -position)
            return sorted(place, key=lambda e: (e[0], place[e])), complete

        text = self._page(LOG_TITLE, as_of=end)
        days = LOG_DAY.findall(text)
        if any(first <= d <= last for d in days):
            pages.append(text)
            covered += days
            if min(days) <= first:
                return result(True)
        for title in self._archives()[:max_archives]:
            text = self._page(title)
            days = LOG_DAY.findall(text)
            if not days:
                continue
            if max(days) < first:
                break  # archives run newest to oldest, so the rest are older still
            if min(days) <= last:
                pages.append(text)
                covered += days
        return result(bool(covered) and min(covered) <= first and max(covered) >= last)


# ---------------------------------------------------------------- Metrics

GRAFANA = "https://grafana.wikimedia.org"
SERVICE_LABELS = (
    "app", "service", "namespace", "kubernetes_namespace", "release", "deployment", "cluster", "job",
)
DEFAULT_SOURCE = "thanos"
MAX_DAYS = 90
# What each common measurement means. Asked for by exact name, because Thanos does not
# list these when asked for "everything about this service".
KNOWN = {
    "container_memory_working_set_bytes": "memory used by each container",
    "container_cpu_usage_seconds_total": "CPU used by each container (counter)",
    "container_cpu_cfs_throttled_periods_total": "how often CPU was limited (counter)",
    "kube_pod_container_status_restarts_total": "container restarts (counter)",
    "kube_pod_container_status_last_terminated_reason": "why a container last stopped, label reason",
    "kube_pod_container_resource_limits": "memory and CPU limits, label resource",
    "kube_deployment_status_replicas_unavailable": "copies of the service that are down",
    "envoy_http_downstream_rq_xx": "HTTP replies by class, label envoy_response_code_class (counter)",
    "envoy_http_downstream_rq_total": "HTTP requests received (counter)",
    "envoy_cluster_upstream_rq_xx": "replies this service got from the services it calls, by class, label envoy_cluster_name (counter)",
    "up": "1 if monitoring can reach it",
    "node_filesystem_avail_bytes": "free disk space, label mountpoint",
    "node_memory_MemAvailable_bytes": "free memory on a server",
    "node_load1": "server load",
    "node_boot_time_seconds": "when a server last started",
    "mysql_up": "1 if the database is running",
    "mysql_global_status_threads_connected": "database connections",
    "mysql_slave_status_seconds_behind_master": "replication delay",
}
# Names in envoy_cluster_name that are not another service: the service itself, and helpers beside it.
CALLS = 'envoy_cluster_name!~"LOCAL_.*|admin_interface|otel_collector.*"'
MAX_POINTS = 1000  # enough to see a problem of an hour in a month
QUOTED = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')


def _utc(moment):
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def _text(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%d %H:%M")


def check_no_future(query):
    """'offset -1h' and '@ <time>' can read data from after the cutoff, so refuse them."""
    bare = QUOTED.sub('""', query)
    if "@" in bare or re.search(r"\boffset\s*-", bare, re.IGNORECASE):
        raise SourceError("'@' and negative 'offset' are not allowed: they can read past the cutoff")


def summarise(points):
    """Turns a line of numbers into the few facts needed to reason about it."""
    points = [(t, v) for t, v in points if v == v and abs(v) != float("inf")]
    if not points:
        return None
    values = [v for _, v in points]
    high = max(points, key=lambda p: p[1])
    low = min(points, key=lambda p: p[1])
    result = {
        "from": _text(points[0][0]), "to": _text(points[-1][0]), "points": len(points),
        "first": values[0], "last": values[-1],
        "average": sum(values) / len(values),
        "highest": high[1], "highest_at": _text(high[0]),
        "lowest": low[1], "lowest_at": _text(low[0]),
    }
    # The moment that best splits the line into a "before" and an "after" level.
    size = len(points)
    margin = max(3, size // 20)
    if size >= 4 * margin:
        running, total, best = 0.0, sum(values), None
        for i, value in enumerate(values[:-1], 1):
            running += value
            if margin <= i <= size - margin:
                before, after = running / i, (total - running) / (size - i)
                score = (after - before) ** 2 * i * (size - i)
                if best is None or score > best[0]:
                    best = (score, i, before, after)
        _, i, before, after = best
        # A tiny change means nothing, so leave it out instead of misleading the agent.
        if abs(after - before) >= 0.1 * max(abs(before), abs(after)):
            result["biggest_shift"] = {"at": _text(points[i][0]), "average_before": before, "average_after": after}
    result["levels"] = [{"from": _text(points[a][0]), "average": sum(values[a:b]) / (b - a)} for a, b in levels(values)]
    return result


def levels(values, most=6):
    """Splits a line into stretches with a clearly different average, as (start, end) positions.
    So "1, 1, 1, 5, 5, 5, 40, 40, 40" becomes three stretches, not one change."""
    size, margin = len(values), max(3, len(values) // 25)
    sums = [0.0]
    for value in values:
        sums.append(sums[-1] + value)

    def best_split(a, b):
        average, found = (sums[b] - sums[a]) / (b - a), None
        spread = sum((v - average) ** 2 for v in values[a:b])
        for i in range(a + margin, b - margin + 1):
            before, after = (sums[i] - sums[a]) / (i - a), (sums[b] - sums[i]) / (b - i)
            gain = (after - before) ** 2 * (i - a) * (b - i) / (b - a)
            # It must be a real step: a quarter higher or lower, and not just the usual going up and down.
            if abs(after - before) >= 0.25 * max(abs(before), abs(after)) and gain > 0 and gain >= 0.15 * spread and (not found or gain > found[0]):
                found = (gain, i)
        return found

    def sudden_end():
        """The start of a last short stretch that is far away from everything just before it, such as a server that went down an hour
        ago. A ticket is often written soon after the trouble began, so this must not be blurred into the time before it."""
        for i in range(max(size - margin, margin), size - 2):
            head, tail = values[i - margin:i], values[i:]
            before, after = sorted(head)[len(head) // 2], sum(tail) / len(tail)
            middle = (before + after) / 2
            if abs(after - before) >= 0.5 * max(abs(before), abs(after)) and all((v > middle) == (after > before) for v in tail) \
                    and (values[i - 1] > middle) != (after > before):
                return i

    end = sudden_end() if size > 4 * margin else None
    parts = [(0, end), (end, size)] if end else [(0, size)]
    while len(parts) < most:
        options = [(split, part) for part in parts if (split := best_split(*part))]
        if not options:
            break
        (_, i), (a, b) = max(options)
        parts.remove((a, b))
        parts = sorted(parts + [(a, i), (i, b)])
    return parts


class Metrics:
    def __init__(self, http, as_of):
        self.http, self.as_of = http, _utc(as_of)
        self._sources = None

    def _get(self, url, params=None):
        try:
            return self.http.request("GET", url, params=params).json()
        except httpx.HTTPStatusError as error:
            detail = error.response.text[:300].replace("\n", " ")
            raise SourceError(f"HTTP {error.response.status_code}: {detail}") from error

    def sources(self):
        if self._sources is None:
            found = self._get(f"{GRAFANA}/api/frontend/settings").get("datasources") or {}
            self._sources = {n: s["uid"] for n, s in found.items()
                             if s.get("type") == "prometheus" and s.get("uid")}
        return sorted(self._sources)

    def _api(self, source, path, params):
        if source not in self.sources():
            raise SourceError(f"Unknown source '{source}'. Use one of: {', '.join(self.sources())}")
        url = f"{GRAFANA}/api/datasources/proxy/uid/{self._sources[source]}/api/v1/{path}"
        body = self._get(url, params)
        if body.get("status") != "success":
            raise SourceError(str(body.get("error") or body)[:300])
        return body["data"]

    def _window(self, days):
        end = self.as_of
        return end - timedelta(days=min(max(days, 0.04), MAX_DAYS)), end

    def _range(self, days):
        start, end = self._window(days)
        return [("start", str(int(start.timestamp()))), ("end", str(int(end.timestamp())))]

    def _now(self, source, query):
        moment = str(int(self.as_of.timestamp()))
        return self._api(source, "query", [("query", query), ("time", moment)])["result"]

    def names(self, label, source=DEFAULT_SOURCE):
        return self._api(source, f"label/{label}/values", self._range(0.04)) or []

    def locate(self, word, source=DEFAULT_SOURCE):
        """Labels whose value contains the word, such as {'namespace': ['eventstreams']}."""
        found = {}
        for label in SERVICE_LABELS:
            values = self._api(source, f"label/{label}/values", self._range(0.04)) or []
            matches = [v for v in values if word.lower() in v.lower()]
            if matches:
                # An exact match first, then the shortest names.
                found[label] = sorted(matches, key=lambda v: (v != word, len(v), v))[:15]
        safe = re.sub(r"[^A-Za-z0-9_-]", "", word)
        servers = self._now(source, f'count by (instance) (up{{instance=~"{safe}[.:].*"}})') if safe else []
        if servers:
            found["instance"] = sorted(s["metric"]["instance"] for s in servers)[:15]
        return found

    def available(self, selector, source=DEFAULT_SOURCE):
        """Known measurements that exist for a selector such as namespace="eventstreams"."""
        selector = selector.strip().strip("{}")
        check_no_future(selector)
        query = " or ".join(
            f'label_replace(count by (site, prometheus) ({name}{{{selector}}}), "measurement", "{name}", "", "")'
            for name in KNOWN
        )
        found = {}
        for row in self._now(source, query):
            labels = row["metric"]
            entry = found.setdefault(
                labels["measurement"], {"meaning": KNOWN[labels["measurement"]], "where": []})
            entry["where"].append({"site": labels.get("site"), "prometheus": labels.get("prometheus"),
                                   "lines": int(float(row["value"][1]))})
        return found

    def other_names(self, selector, words=(), source=DEFAULT_SOURCE, limit=60):
        """Measurements specific to one service. The list can be incomplete."""
        selector = "{" + selector.strip().strip("{}") + "}"
        names = self._api(source, "label/__name__/values", [("match[]", selector), *self._range(0.04)]) or []
        if words:
            names = [n for n in names if any(w.lower() in n.lower() for w in words)]
        return {"total": len(names), "names": names[:limit]}

    def read(self, query, days=3, max_series=12, source=DEFAULT_SOURCE, keep_points=False):
        """Reads one measurement up to the cutoff and summarises each line."""
        check_no_future(query)
        start, end = self._window(days)
        step = max(60, int((end - start).total_seconds() / MAX_POINTS))
        data = self._api(source, "query_range", [("query", query), *self._range(days), ("step", str(step))])
        lines = []
        for series in data["result"]:
            points = [(float(t), float(v)) for t, v in series["values"]]
            facts = summarise(points)
            if facts:
                if keep_points:  # a thinner copy, enough to draw
                    facts["points"] = [[int(t), round(v, 2)] for t, v in points[::max(1, len(points) // 200)] if v == v]
                lines.append({"labels": series["metric"], **facts})
        lines.sort(key=lambda s: s["highest"], reverse=True)
        return {
            "source": source, "query": query, "step_seconds": step,
            "window": [_text(start.timestamp()), _text(end.timestamp())],
            "series_total": len(lines), "series": lines[:max_series],
            "note": None if lines else "No data. This does not mean that nothing was wrong.",
        }


# ---------------------------------------------------------------- Alarms

class AlarmLog:
    """Every message of Wikimedia's own alarms, from the public log source inside Grafana. It goes back about half a year."""
    PAGE, MOST_PAGES, CHUNK = 1000, 5, timedelta(days=15)

    def __init__(self, http):
        self.http, self._address = http, None

    def _get(self, url, params=None):
        try:
            return self.http.request("GET", url, params=params).json()
        except httpx.HTTPStatusError as error:
            detail = error.response.text[:200].replace("\n", " ")
            raise SourceError(f"HTTP {error.response.status_code}: {detail}") from error

    def _read(self, query, start, end, limit):
        """The newest lines of a period, as (when, server or address, status, text). The moment 'end' itself is not included."""
        if self._address is None:
            found = self._get(f"{GRAFANA}/api/frontend/settings").get("datasources") or {}
            uid = next((s["uid"] for s in found.values() if s.get("type") == "loki" and s.get("uid")), None)
            if not uid:
                raise SourceError("Grafana offers no public log source")
            self._address = f"{GRAFANA}/api/datasources/proxy/uid/{uid}/loki/api/v1/query_range"
        body = self._get(self._address, [("query", query), ("start", str(start)), ("end", str(end)), ("limit", str(limit)), ("direction", "backward")])
        if body.get("status") != "success":
            raise SourceError(str(body.get("error") or body)[:200])
        return [(int(moment), one["stream"].get("instance", ""), one["stream"].get("status", ""), text)
                for one in body["data"]["result"] for moment, text in one["values"]]

    def has_lines(self, start, end):
        """Does the log hold anything for this period? If not, 'nothing found' says nothing."""
        return bool(self._read('{channel="alert"}', _nano(start), _nano(end), 1))

    def between(self, start, end, words=()):
        """Returns (lines from old to new, whether all of them were read). A word can be in the text or in the server name."""
        queries = ['{channel="alert"}']
        if words:
            wanted = "|".join(re.escape(w.replace("`", "")) for w in words)
            queries = [f'{{channel="alert"}} |~ `(?i)({wanted})`', f'{{channel="alert",instance=~`(?i).*({wanted}).*`}}']
        lines, complete = set(), True
        for query in queries:
            last = end
            while last > start:
                first = max(start, last - self.CHUNK)
                stop = _nano(last)
                for _ in range(self.MOST_PAGES):
                    page = self._read(query, _nano(first), stop, self.PAGE)
                    lines.update(page)
                    if len(page) < self.PAGE:
                        break
                    stop = min(row[0] for row in page)
                else:
                    complete = False
                last = first
        return [(datetime.fromtimestamp(row[0] / 10**9, timezone.utc), *row[1:]) for row in sorted(lines)], complete


def _nano(moment):
    return int(moment.timestamp()) * 10**9
