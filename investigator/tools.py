"""The questions the agent can ask. To add one, write one function with @tool above it.

Every tool only reads, never looks past the time limit, and returns a list of Evidence.
The same list of tools serves our agent, the command line and later the MCP server.
"""
import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .sources import CALLS, GERRIT, GITILES, GRAFANA, KNOWN, PHABRICATOR, AlarmLog, DeploymentLog, Gerrit, Metrics, Phabricator, SourceError, gerrit_time, ticket_at

MAX_ROWS = 30
CODE_LIMIT = 7000  # characters of code shown for one change, or 12000 for one chosen file
INTERESTING = re.compile(r"error|fail|memory|heap|connect|client|lag|latency|duration|queue|timeout|restart|reject|disconnect", re.IGNORECASE)


class Evidence(BaseModel):
    """The one shape in which every tool answers."""
    source: str
    summary: str = Field(max_length=14000)
    # measured: read from a system. claimed: said by a person, so it may be wrong.
    kind: Literal["measured", "claimed"] = "measured"
    quality: Literal["complete", "partial", "empty"] = "complete"
    happened_at: datetime | None = None
    data: dict[str, Any] = {}
    link: str | None = None

    @property
    def fingerprint(self):
        text = "|".join([self.source, self.kind, str(self.happened_at), self.summary])
        return hashlib.sha256(text.encode()).hexdigest()[:32]


@dataclass
class Context:
    """What a tool may use. Set by our code when a run starts, never by the agent."""
    http: Any
    ticket: str
    as_of: datetime
    phabricator_token: str
    opened: datetime | None = None  # when the ticket was written, once that is known
    comments: bool = False  # whether to read what people wrote under the ticket


@dataclass
class Tool:
    name: str
    purpose: str
    arguments: type[BaseModel]
    run: Callable


TOOLS: dict[str, Tool] = {}


def tool(purpose):
    """Adds a function to TOOLS. Its second parameter's type says what the agent must supply."""
    def add(function):
        arguments = function.__annotations__["asked"]
        TOOLS[function.__name__] = Tool(function.__name__, purpose, arguments, function)
        return function
    return add


class ToolError(RuntimeError):
    """A message the agent can act on, such as a wrong project name."""


# ---------------------------------------------------------------- What the agent may supply

Word = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=80)]
Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:-]{1,80}$")]
Project = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_./-]{3,100}$")]


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArguments(Arguments):
    """No input needed."""


class FindService(Arguments):
    name: Name = Field(description="Service, or server such as es1039")


class ReadMetric(Arguments):
    measurement: Annotated[str, StringConstraints(pattern=r"^[A-Za-z_:][A-Za-z0-9_:]{1,120}$")] = Field(
        description="One of the names returned by find_service")
    label: Name = Field(description="Label returned by find_service, such as namespace, app or instance")
    value: Name = Field(description="Value of that label. For a server, its name without the port")
    days: float = Field(3, ge=0.1, le=90, description="How far back to look closely. The last 30 days are always added")
    reason: Name | None = Field(None, description="Only for terminated_reason, such as OOMKilled")
    http_class: int | None = Field(None, ge=1, le=5, description="Only for rq_xx: 5 means 5xx errors")


When = Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2})?$")]


class Period(Arguments):
    start: When = Field(description="YYYY-MM-DD, or YYYY-MM-DD HH:MM")
    end: When = Field(description="The same. A date without a time includes that whole day")

    def limited(self, as_of, most=None):
        """The asked period, cut off at the time limit. most: how many days are allowed. A longer period then loses its oldest part.
        Without it, a period of more than 31 days is refused."""
        try:
            start, end = (datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in (self.start, self.end))
        except ValueError as error:
            raise ToolError(f"Not a real date: {error}") from error
        end += timedelta(days=1) if len(self.end) == 10 else timedelta(minutes=1)
        if start >= end:
            raise ToolError("start is after end")
        if start >= as_of:
            raise ToolError(f"That period is in the future. The time now is {as_of:%Y-%m-%d %H:%M} UTC")
        end = min(end, as_of)
        if most:
            return max(start, end - timedelta(days=most)), end
        if end - start > timedelta(days=31):
            raise ToolError("Ask for 31 days or less")
        return start, end


class SearchDeployments(Period):
    """At most 31 days."""
    words: list[Word] = Field(default=[], max_length=6, description="An entry matches if it has any of these. "
                              "Leave empty to see everything, best for a few hours only")


class SearchAlarms(Period):
    """At most 31 days. Without words, at most one day."""
    words: list[Word] = Field(default=[], max_length=6, description="A service, a server or the name of an alarm, any of them. "
                              "Leave empty to see every alarm of a few hours, of all services")


class SearchChanges(Period):
    """With words, the period can be up to three years. Without words, at most 31 days."""
    project: Project = Field(description="Full Gerrit project, such as operations/deployment-charts or mediawiki/core")
    words: list[Word] = Field(default=[], max_length=6, description="Words in the commit message or in a file name, any of them")


class ReadFile(Arguments):
    project: Project = Field(description="Full Gerrit project, such as pywikibot/core")
    file: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.][A-Za-z0-9_./+@ -]{0,200}$")] = Field(
        description="Path inside the project, such as scripts/newitem.py. In an error trace, leave out the folder on that person's computer")
    word: Word | None = Field(None, description="Show the places with this text. Best for a line that you know from an error trace")
    line: int | None = Field(None, ge=1, le=200_000, description="Show the code around this line")


class ReadChange(Arguments):
    number: int = Field(ge=1, le=99_999_999)
    file: str | None = Field(None, max_length=200, description="Full file name, to read all of that file's changes")
    word: Word | None = Field(None, description="Only show changed lines with this word, from every file")


# ---------------------------------------------------------------- Cleaning

def shorten(text, limit):
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + f" [shortened, {len(text) - limit} more characters]"


def number(value):
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.2f}".rstrip("0").rstrip(".")


LAST_STEPS = 4  # of an error trace


def tidy_ticket(text):
    """Drops the 'time host program[id]:' that starts every line of a pasted server log, and the beginning of a long
    error trace. The end of a trace says which line failed, so the last steps and the error message stay."""
    def end_of_trace(found):
        lines = [line for line in found[0].split("\n")[1:] if line.strip(" \t~^")]  # some versions of Python underline the code
        starts = [i for i, line in enumerate(lines) if line.lstrip().startswith("File ")]
        cut = starts[-LAST_STEPS] if len(starts) > LAST_STEPS else 0
        note = f" [the first {len(starts) - LAST_STEPS} of {len(starts)} steps are left out]" if cut else ""
        return "\n".join([found[0].split("\n")[0] + note, *lines[cut:]]) + "\n"
    text = re.sub(r"^\d{4}-\d{2}-\d{2}T\S+ \S+ \S+\[\d+\]: ?", "", text, flags=re.MULTILINE)
    return re.sub(r"^Traceback .*\n(?:[ \t].*\n)+", end_of_trace, text, flags=re.MULTILINE)


def names_any(text, words):
    """Does a log entry name one of these words? The address of the code review site is in most entries, so it does not
    count. Otherwise a search for the service "gerrit" would find every code change."""
    text = re.sub(r"\[\[gerrit:|\{\{gerrit\||https?://gerrit\.wikimedia\.org", " ", text.lower())
    return any(w.lower() in text for w in words)


def tidy_log(entries):
    """Removes wiki marks, keeps the numbers of code changes, and joins entries that belong together:
    START and DONE of one action, or the same action repeated within two hours."""
    groups, latest = [], {}
    for when, text in entries:
        text = re.sub(r"\[\[gerrit:(\d+)\|([^\]]*)\]\]", r"change \1: \2", text)
        text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
        text = re.sub(r"</?nowiki>|, diff saved to .*$| \(exit_code=0\)| \[reason: no reason[^\]]*\]", "", text)
        text = re.sub(r": (?:START|END \(PASS\)) - ", ": ", text)
        text = re.sub(r"(helmfile \[[^\]]*\]) (?:START|DONE) ", r"\1 ", text).strip()
        group = latest.get(text)
        if group and when - group["last"] <= timedelta(hours=2):
            group["last"], group["times"] = when, group["times"] + 1
        else:
            latest[text] = {"first": when, "last": when, "times": 1, "text": text}
            groups.append(latest[text])
    return [(g["first"], g["text"] + (f" [{g['times']} entries until {g['last']:%m-%d %H:%M}]" if g["times"] > 1 else ""))
            for g in groups]


def listing(source, words, start, end, matches, complete, checked, link, notes=()):
    """The shared layout for anything that is a list of dated lines."""
    wanted = f"matching {', '.join(words)}" if words else "(all)"
    title = f"{source[:1].upper()}{source[1:]} {wanted}, {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC, {checked}"
    warning = [*notes, *([] if complete else ["Warning: part of this period could not be read."])]
    if not matches:
        return [Evidence(source=source, quality="empty" if complete else "partial", link=link,
                         summary="\n".join([f"{title}: nothing found.", *warning]))]
    shown = matches[-MAX_ROWS:]
    cut = len(shown) < len(matches)
    lines = [f"{title}: {len(matches)} found" + (f", latest {len(shown)} shown. Ask for a shorter period to see the rest" if cut else "")]
    lines += [f"- {when:%Y-%m-%d %H:%M} {shorten(text, 220)}" for when, text in shown]
    return [Evidence(source=source, summary="\n".join(lines + warning), link=link,
                     happened_at=shown[0][0] if len(shown) == 1 else None,
                     quality="partial" if cut or not complete else "complete")]


# ---------------------------------------------------------------- The tools

@tool("What was reported, and what has been said since?")
def read_ticket(context, asked: NoArguments):
    phabricator = Phabricator(context.http, context.phabricator_token)
    task = phabricator.ticket(context.ticket)
    opened = datetime.fromtimestamp(task["fields"]["dateCreated"], timezone.utc)
    context.opened = opened
    if opened > context.as_of:
        raise ToolError(f"{context.ticket} did not exist yet at {context.as_of:%Y-%m-%d %H:%M:%S} UTC")
    view = ticket_at(task, phabricator.history(context.ticket), int(context.as_of.timestamp()))
    link = f"{PHABRICATOR}/{context.ticket}"
    found = [Evidence(source="ticket", kind="claimed", happened_at=opened, link=link,
                      summary=f"{view['title']}\n\n{shorten(tidy_ticket(view['description']), 4000)}")]
    if not context.comments:
        return found
    comments = [Evidence(source="ticket comment", kind="claimed", link=link, summary=shorten(tidy_ticket(c["text"]), 1200),
                         happened_at=datetime.fromtimestamp(c["at"], timezone.utc))
                for c in view["comments"] if "Mentioned in SAL (#wikimedia-operations)" not in c["text"][:120]]  # already in the log
    return found + comments[-MAX_ROWS:]


def selector(label, value):
    if label == "instance":
        safe = re.escape(value.split(":")[0]).replace("\\", "\\\\")
        return f'instance=~"{safe}[.:].*"'
    return f'{label}="{value}"'


@tool("How is a service or server labelled, and what is measured about it?")
def find_service(context, asked: FindService):
    metrics = Metrics(context.http, context.as_of)
    located = metrics.locate(asked.name)
    if not located:
        return [Evidence(source="metrics", quality="empty", summary=f"No label in the metrics contains '{asked.name}'. That is not "
                         "a problem of the service: it may have another name. Web addresses often do. Try one word of it.")]
    available = {label: metrics.available(selector(label, asked.name)) for label in ("namespace", "app", "instance")
                 if label in located and (label == "instance" or asked.name in located[label])}
    lines = [f"Where '{asked.name}' appears:"]
    lines += [f"- {label}: {', '.join(values[:6])}" for label, values in located.items()]
    for label, found in available.items():
        if found:
            lines.append(f"Measurements with label={label}, value={asked.name}:")
            lines += [f"- {name}: {entry['meaning']}" for name, entry in found.items()]
    exact = next((label for label in ("app", "namespace", "instance") if available.get(label)), None)
    if exact:
        try:
            names = metrics.other_names(selector(exact, asked.name), limit=5000)["names"]
        except (SourceError, httpx.HTTPError):
            names = []
        more = sorted((n for n in names if n not in KNOWN and INTERESTING.search(n)))[:40]
        if more:
            lines.append(f"Other measurements with label={exact}, value={asked.name} (some of {len(names)}, names only):")
            lines.append(", ".join(more))
    return [Evidence(source="metrics", summary="\n".join(lines), data={"located": located, "available": available},
                     quality="complete" if any(available.values()) else "partial")]


# Disks that exist only in memory. They are always tiny, and would look like a full disk.
REAL_DISK = 'fstype!~"tmpfs|devtmpfs|ramfs|overlay|squashfs|fuse.*"'


def metric_query(name, chosen, days):
    """The agent chooses what to read. Our code decides how, so the agent never writes a query."""
    inside, megabyte = f"{name}{{{chosen}}}", 1048576
    if name == "node_filesystem_avail_bytes":
        return f"min by (instance, mountpoint) ({name}{{{chosen},{REAL_DISK}}}) / {megabyte}", "MB"
    if name == "node_memory_MemAvailable_bytes":
        return f"min by (instance) ({inside}) / {megabyte}", "MB"
    if name == "container_memory_working_set_bytes":
        return f"max by (site) ({inside}) / {megabyte}", "MB, highest single container"
    if name == "kube_pod_container_resource_limits":
        return f"max by (site, resource) ({inside})", "memory in MB, CPU in cores"
    if name == "node_boot_time_seconds":
        return f"(time() - max by (instance) ({inside})) / 3600", "hours since last start"
    if name in ("up", "mysql_up"):
        return f"min by (instance, job) ({inside})", "1 is reachable"
    if "(counter)" in KNOWN.get(name, "") or (name not in KNOWN and re.search(r"_(total|count|sum|bucket)$", name)):
        window, unit = ("1d", "per day") if days >= 4 else ("1h", "per hour")
        if name == "envoy_cluster_upstream_rq_xx":
            return f"sum by (site, envoy_cluster_name, envoy_response_code_class) (increase({name}{{{chosen},{CALLS}}}[{window}]))", unit
        by = "site, envoy_response_code_class" if name.endswith("rq_xx") else "site"
        return f"sum by ({by}) (increase({inside}[{window}]))", unit
    if name.startswith("kube_"):
        return f"sum by (site) ({inside})", "number of containers or copies"
    return f"max by (instance) ({inside})", "value"


def read_lines(metrics, measurement, chosen, days):
    """Reads a measurement and returns (result, unit), with memory limits in MB like all other memory."""
    query, unit = metric_query(measurement, chosen, days)
    result = metrics.read(query, days)
    if measurement == "kube_pod_container_resource_limits":
        for series in result["series"]:
            if series["labels"].get("resource") == "memory":
                for key in ("first", "last", "average", "highest", "lowest"):
                    series[key] /= 1048576
                for level in series["levels"]:
                    level["average"] /= 1048576
    return result, unit


def where_from(series):
    return ", ".join(f"{k}={v}" for k, v in series["labels"].items()) or "all"


def describe_levels(series):
    """Says when the level changed. A steady line gets no judgement: a steady problem is still a problem."""
    levels = series["levels"]
    if len(levels) == 1 and abs(series["last"] - levels[0]["average"]) > 0.4 * max(abs(series["last"]), abs(levels[0]["average"])):
        return f"Around {number(levels[0]['average'])} for most of this period, but it ended at {number(series['last'])}"
    if len(levels) == 1:
        return f"Steady around {number(levels[0]['average'])} for this whole period, so if this is a problem, it began earlier"
    return "Level: " + ", then ".join(f"about {number(p['average'])} from {p['from']}" for p in levels)


AT_THE_TOP = ". THIS IS AT OR NEAR ITS MAXIMUM: it can hardly rise any further, so a flat line here does not mean healthy"
NEARLY_ALL = 0.9  # of the copies. One spare copy (a canary) often stays healthy, so 16 of 17 counts as full


def compared_with(metrics, asked, chosen, result):
    """Puts a number beside the one it must be compared with. Without it, the number says little."""
    try:
        if asked.measurement == "container_memory_working_set_bytes":
            limits = metrics.read(f'max by (site) (kube_pod_container_resource_limits{{{chosen},resource="memory"}}) / 1048576', asked.days)
            limit = {str(s["labels"].get("site")): s["last"] for s in limits["series"]}
            return [f"- {where_from(s)}: the memory limit is {number(limit[site])} MB, so the last value is {100 * s['last'] / limit[site]:.0f}% "
                    f"of it and the highest {100 * s['highest'] / limit[site]:.0f}%{AT_THE_TOP if s['average'] >= 0.97 * limit[site] else ''}"
                    for s in result["series"] if limit.get(site := str(s["labels"].get("site")))]
        if asked.measurement == "node_filesystem_avail_bytes":
            sizes = metrics.read(f"max by (instance, mountpoint) (node_filesystem_size_bytes{{{chosen},{REAL_DISK}}}) / 1048576", asked.days)
            size = {where_from(s): s for s in sizes["series"] if s["last"]}
            return [f"- {name}: the disk is {number(size[name]['last'])} MB, so {100 * s['last'] / size[name]['last']:.1f}% is free at the end"
                    + (f". Its size was {number(size[name]['first'])} MB at the start" if abs(size[name]["first"] / size[name]["last"] - 1) > 0.01 else "")
                    for s in result["series"] if (name := where_from(s)) in size]
        if asked.measurement == "kube_pod_container_status_last_terminated_reason":
            plain = selector(asked.label, asked.value)
            by, days, restarts = "by (site, container)", min(asked.days, 2), "kube_pod_container_status_restarts_total"

            def at_the_end(query):
                return {(s["labels"].get("site"), s["labels"].get("container")): s["last"] for s in metrics.read(query, days, max_series=60)["series"]}
            hit = at_the_end(f"sum {by} ({asked.measurement}{{{chosen}}})")
            copies = at_the_end(f"count {by} ({restarts}{{{plain}}})")
            stops = at_the_end(f"sum {by} (increase({restarts}{{{plain}}}[1d]))")
            lines = ["This counts containers whose most recent stop had this reason. It is not a number of stops. At the end, by container:"]
            for where, count in sorted(hit.items(), key=lambda h: -h[1])[:8]:
                if count >= 1 and copies.get(where):
                    lines.append(f"- site={where[0]}, container={where[1]}: {number(count)} of its {number(copies[where])} copies, and "
                                 f"{number(stops.get(where, 0))} restarts of this container in the last day{AT_THE_TOP if count >= NEARLY_ALL * copies[where] else ''}")
            return lines
    except (SourceError, httpx.HTTPError):
        pass  # the comparison is an extra
    return []


@tool("How did one measurement change, up to now?")
def read_metric(context, asked: ReadMetric):
    chosen, notes = selector(asked.label, asked.value), []
    if asked.reason:
        chosen += f',reason="{asked.reason}"'
        notes.append(f"reason={asked.reason}")
    if asked.http_class:
        chosen += f',envoy_response_code_class="{asked.http_class}"'
        notes.append(f"HTTP {asked.http_class}xx")
    metrics = Metrics(context.http, context.as_of)
    result, unit = read_lines(metrics, asked.measurement, chosen, asked.days)

    meaning = KNOWN.get(asked.measurement, asked.measurement).split(",")[0].split(" (")[0]
    title = ", ".join([f"{meaning} ({unit}) for {asked.label}={asked.value}", *notes,
                       f"{result['window'][0]} to {result['window'][1]} UTC"])
    if not result["series"]:
        return [Evidence(source="metrics", quality="empty", data=result,
                         summary=f"{title}: no data. This does not mean that nothing was wrong.")]
    lines = [f"{title}:"]
    for series in result["series"]:
        lines.append(f"- {where_from(series)}: average {number(series['average'])}, first {number(series['first'])}, "
                     f"last {number(series['last'])}, highest {number(series['highest'])} at {series['highest_at']}, "
                     f"lowest {number(series['lowest'])} at {series['lowest_at']}")
        lines[-1] += ". " + describe_levels(series)
    if result["series_total"] > len(result["series"]):
        lines.append(f"Showing {len(result['series'])} of {result['series_total']}.")
    lines += compared_with(metrics, asked, chosen, result)
    if asked.days < 30:
        history, unit = read_lines(metrics, asked.measurement, chosen, 30)
        lines.append(f"The last 30 days ({unit}):")
        lines += [f"- {where_from(s)}: {describe_levels(s)}. Highest {number(s['highest'])} at {s['highest_at']}" for s in history["series"]]
    return [Evidence(source="metrics", summary="\n".join(lines), data=result)]


@tool("What was deployed, restarted or maintained?")
def search_deployments(context, asked: SearchDeployments):
    start, end = asked.limited(context.as_of)
    entries, complete = DeploymentLog(context.http).between(start, end)
    words = asked.words
    found = [e for e in entries if names_any(e[1], words)]
    matches, others = tidy_log(found), len(entries) - len(found) if words else 0
    notes = [f"{others} other entries in this period do not contain these words. A change can go live through a more general "
             "action that does not name the service. To see everything, leave the words empty and ask for a few hours."] if others else []
    return listing("deployment log", asked.words, start, end, matches if words else tidy_log(entries), complete,
                   f"{len(entries)} entries checked", "https://sal.toolforge.org/production", notes)


ALARM = re.compile(r"^\[\w+(?::\d+)?\]\s+(.+?)(?:\s+\((.*)\))?\s*$", re.DOTALL)  # [firing] Name (short text - long text)
QUIET = timedelta(hours=12)  # an alarm that is silent for longer than this, and then goes off, counts as a new time


def group_alarms(lines):
    """Puts the messages of one alarm together, because one problem can send hundreds. Those that began last come last."""
    groups = {}
    for when, place, status, text in lines:
        found = ALARM.match(text.strip())
        name, detail = (shorten(found[1], 80), found[2] or "") if found else (shorten(text, 80), "")
        short, _, long = detail.partition(" - ")
        detail = short if not long.strip(" -,") or long.startswith(short) else detail  # often the same words twice
        group = groups.setdefault(name, {"name": name, "times": [], "ended": None, "places": set(), "detail": "", "messages": 0})
        if status == "resolved" or text.startswith("[resolved"):
            group["ended"] = when
            continue
        times = group["times"]
        if times and when - times[-1][1] <= QUIET:
            times[-1][1] = when
        else:
            times.append([when, when])
        group["messages"] += 1
        group["places"] |= {place} if place and place != "unknown" else set()
        group["detail"] = detail or group["detail"]
    return sorted((g for g in groups.values() if g["times"]), key=lambda g: g["times"][-1][0])


def describe_alarm(group):
    first, last = group["times"][0][0], group["times"][-1][1]
    starts = [f"{a:%m-%d %H:%M}" for a, _ in group["times"]]
    began = f"went off {starts[0]}" if len(starts) == 1 else f"went off {len(starts)} separate times, the latest from {', '.join(starts[-4:])}"
    ended = f"end reported {group['ended']:%m-%d %H:%M}" if group["ended"] and group["ended"] >= last else "no end was reported after that"
    places = sorted(group["places"])
    where = f", on {', '.join(places)}" if 0 < len(places) <= 3 else f", on {len(places)} servers or addresses" if places else ""
    page = " THIS ONE CALLS AN ENGINEER, so monitoring takes it seriously." if "#page" in group["detail"] else ""
    return (f"- {group['name']}:{page} {began}. {group['messages']} message{'s' if group['messages'] > 1 else ''}, first {first:%m-%d %H:%M}, last {last:%m-%d %H:%M}, {ended}{where}. "
            f"Last text: {shorten(group['detail'], 180) or 'none'}")


@tool("Which of Wikimedia's own alarms went off, and in what order?")
def search_alarms(context, asked: SearchAlarms):
    start, end = asked.limited(context.as_of)
    if not asked.words and end - start > timedelta(days=1, minutes=1):
        raise ToolError("Without words, ask for one day or less. All services together send hundreds of alarms a day")
    log = AlarmLog(context.http)
    lines, complete = log.between(start, end, asked.words)
    groups = group_alarms(lines)
    title = (f"Alarms {'with ' + ', '.join(asked.words) if asked.words else 'of all services'}, {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC, "
             f"{len(lines)} messages")
    if not groups:
        known = log.has_lines(start, end)
        return [Evidence(source="alarms", quality="empty" if known else "partial", link=GRAFANA, summary=f"{title}: no alarm went off. " + (
            "This does not mean that nothing was wrong: there may be no alarm for it, or its text does not have these words." if known else
            "But the log holds no lines at all for this period, so this says nothing."))]
    shown = groups[-MAX_ROWS:]
    text = [f"{title}: {len(groups)} different alarms, the one that began last is at the bottom"
            + (f". Only the last {len(shown)} are shown" if len(shown) < len(groups) else "")]
    text += [] if complete else ["Warning: there were more messages than could be read, so the oldest are missing."]
    text += [describe_alarm(g) for g in shown]
    summary = "\n".join(text)
    return [Evidence(source="alarms", summary=shorten(summary, 13500), link=GRAFANA,
                     quality="complete" if complete and len(shown) == len(groups) and len(summary) <= 13500 else "partial")]


def no_project(gerrit, name):
    """An empty answer about a project that does not exist looks like 'nothing changed'. So say that the name is wrong, and which names are close.
    Returns None if the project does exist."""
    part = name.rstrip("/").rsplit("/", 1)[-1]
    try:
        if gerrit.has_project(name):
            return None
        close = gerrit.projects(part) or gerrit.projects(re.split(r"[-_.]", part)[0])
    except (httpx.HTTPError, ValueError):
        return ToolError(f"Gerrit shows nothing for '{name}', and it could not be checked whether that project exists")
    return ToolError(f"Gerrit has no project '{name}', so this says nothing about its changes or code. Write big and small letters exactly. "
                     + (f"Names that are close: {', '.join(close[:12])}" if close else "No other project has a name like it"))


@tool("Which code or configuration changes went in?")
def search_changes(context, asked: SearchChanges):
    most = 3 * 365 if asked.words else 31
    start, end = asked.limited(context.as_of, most)
    gerrit = Gerrit(context.http)
    rows, complete = gerrit.merged(asked.project, start, end, asked.words)
    if not rows and (problem := no_project(gerrit, asked.project)):
        raise problem

    def line(row):  # a word can also be in the message or in a file name. Without a hint, such a match looks like a mistake
        unseen = asked.words and not any(w.lower() in row["subject"].lower() for w in asked.words)
        return f"{row['_number']}: {row['subject']}{' (the word is in its message or a file name)' if unseen else ''}"
    # Only these fields: others, such as comment counts, show things that happened later.
    matches = sorted((gerrit_time(r["submitted"]), line(r)) for r in rows)
    notes = ["Merged means accepted into the code. It may have gone live later: check the deployment log."] if rows else []
    if start > datetime.fromisoformat(asked.start).replace(tzinfo=timezone.utc):
        notes.append(f"Only the last {'three years' if asked.words else '31 days'} of the period you asked for were searched.")
    return listing(f"changes in {asked.project}", asked.words, start, end, matches, complete,
                   f"{len(rows)}{'' if complete else '+'} merged", GERRIT, notes)


def wrong_path(gerrit, asked, as_of):
    name = asked.file.rsplit("/", 1)[-1]
    try:
        found = gerrit.paths(asked.project, name, as_of)
    except (httpx.HTTPError, ValueError):
        found = []
    return ToolError(f"{asked.project} has no file '{asked.file}'. " + (f"A file with this name is at: {', '.join(found[:5])}" if found else
                     "Check the path, or find it with search_changes and a part of its name"))


DEFINITION = re.compile(r"^\s*((public|private|protected|static|final|abstract|async|export|default)\s+)*(function|def|class|func|fn|sub)\b")


def end_of_block(code, start, most=150):
    """The last line of the function that begins on this line, or the line itself. An answer is often in the last lines of a function,
    such as what it returns. It goes by the indentation, so it works for most languages."""
    if not DEFINITION.match(code[start]):
        return start
    def depth(text):
        text = text.expandtabs(4)
        return len(text) - len(text.lstrip())
    own, begun = depth(code[start]), False
    for n in range(start + 1, min(len(code), start + most)):
        if not code[n].strip():
            continue
        if depth(code[n]) > own:
            begun = True
        elif begun:
            return n if code[n].strip()[0] in "})]" or code[n].strip() == "end" else n - 1
    return min(len(code), start + most) - 1


@tool("What does the code of one file say at this moment, and what changed in it lately? For a software bug")
def read_file(context, asked: ReadFile):
    if ".." in asked.file or ".." in asked.project:
        raise ToolError("Give the path from the top of the project, without '..'")
    gerrit = Gerrit(context.http)
    try:
        history = gerrit.file_history(asked.project, asked.file)
    except httpx.HTTPStatusError as error:
        if error.response.status_code in (401, 403, 404):
            raise (no_project(gerrit, asked.project) or wrong_path(gerrit, asked, context.as_of)) from error
        raise
    if not history:
        raise wrong_path(gerrit, asked, context.as_of)
    seen = [entry for entry in history if entry[0] <= context.as_of]
    if not seen:
        raise ToolError("This file changed too often since then, or did not exist yet, so its code at that time cannot be shown")
    when, version, _ = seen[0]
    code = gerrit.file(asked.project, asked.file, version).split("\n")
    if asked.word:
        places = [i for i, text in enumerate(code) if asked.word.lower() in text.lower()]
        around = 10 if len(places) <= 3 else 3
        spans = [(i - around, max(i + around, end_of_block(code, i) if len(places) <= 3 else 0)) for i in places[:12]]
    else:
        i = min(asked.line or 1, len(code)) - 1
        spans = [(i - 30, max(i + 100, end_of_block(code, i)))] if asked.line else [(0, 180)]
    wanted = sorted({n for first, last in spans for n in range(max(0, first), min(len(code), last + 1))})
    lines = [f"File {asked.file} in {asked.project}, {len(code)} lines, last changed {when:%Y-%m-%d %H:%M} UTC. This is the newest version at "
             "this moment. Somebody can still use an older copy: then a line in their error trace has another number.", "Latest changes to this file:",
             *(f"- {at:%Y-%m-%d} {shorten(title, 120)}" for at, _, title in seen[:8]), ""]
    if asked.word:
        lines.append(f"Places with '{asked.word}': {len(places)}{', the first 12 are shown' if len(places) > 12 else ''}")
    previous = None
    for n in wanted:
        if previous is not None and n > previous + 1:
            lines.append("...")
        lines.append(f"{n + 1}: {code[n].rstrip()}")
        previous = n
        if sum(map(len, lines)) + len(lines) > 11500:
            break
    if previous is not None and previous + 1 < len(code):
        lines.append(f"[The file goes on. Line {previous + 2} and later are not shown here. To read on, ask for line {previous + 32}]")
    text = "\n".join(lines)
    whole = previous == (wanted[-1] if wanted else None) and (bool(asked.word and len(places) <= 12) or len(wanted) == len(code))
    return [Evidence(source="source code", happened_at=when, link=f"{GITILES}/{asked.project}/+/{version}/{asked.file}",
                     quality="empty" if asked.word and not places else "complete" if whole else "partial", summary=shorten(text, 12000))]


def split_patch(patch):
    """A patch as [{file, code, added, removed}], without the lines that only Git needs."""
    files = []
    for part in re.split(r"(?=^diff --git )", patch, flags=re.MULTILINE):
        header = re.match(r"diff --git a/(\S+) b/(\S+)", part)
        if not header:
            continue
        part = re.sub(r"\n-- \n[\d.]+\s*\Z", "\n", part)  # Git's signature under the last file
        lines = [line for line in part.split("\n")[1:]
                 if not re.match(r"index [0-9a-f]|--- |\+\+\+ |similarity index|\\\\ No newline", line)]
        files.append({"file": header[2], "code": "\n".join(lines).strip("\n"),
                      "added": sum(line.startswith("+") for line in lines), "removed": sum(line.startswith("-") for line in lines)})
    return files


def really_changed(files):
    """Leaves out lines that were only moved: removed in one place and added, word for word, in another. A new version of a
    copied library looks like hundreds of changes, and hides the few that count. Returns (files, number of lines left out)."""
    def count(sign):
        lines = {}
        for file in files:
            for line in file["code"].split("\n"):
                if line.startswith(sign) and line[1:].strip():
                    lines[line[1:].strip()] = lines.get(line[1:].strip(), 0) + 1
        return lines
    added, removed = count("+"), count("-")
    moved = {text: min(n, removed[text]) for text, n in added.items() if text in removed}
    left, total, result = {"+": dict(moved), "-": dict(moved)}, sum(moved.values()), []
    for file in files:
        kept = []
        for line in file["code"].split("\n"):
            text = line[1:].strip()
            if line[:1] in ("+", "-") and left[line[0]].get(text):
                left[line[0]][text] -= 1
            elif line[:1] in ("+", "-") and text:
                kept.append(line)
        result.append({**file, "code": "\n".join(kept)})
    return result, total


SETTINGS_FILE = re.compile(r"\.(ya?ml|json|toml|ini|cfg|conf|properties|php|pp|erb)$")
SETTING = re.compile(r"^[+-]\s*(?:- )?([\w.:$/'\"\[\]-]+?)\s*(?::|=>|=)\s+(\S.*)$")


def changed_settings(files, most=25):
    """Settings that had one value before and another after, as 'name: old -> new', with any comment beside them.
    In a long change they are easy to read past. Settings with a comment come first, because someone found them worth a warning."""
    rows = []
    for file in files:
        if not SETTINGS_FILE.search(file["file"]) or LESS_LIKELY.search(file["file"]):
            continue
        values = {}
        for line in file["code"].split("\n"):
            found = SETTING.match(line)
            if not found or "{{" in line:
                continue
            value, _, comment = found[2].partition(" #")
            value = re.sub(r"^&\S+\s+", "", value.strip()).rstrip(",;").strip("\"' ")
            if value and value[0] not in "*&{[":  # a reference to another place, or the start of a list
                old, new, comments = values.setdefault(found[1].strip("\"'"), ([], [], []))
                (new if line[0] == "+" else old).append(value)
                comments += [(value, f"{'new' if line[0] == '+' else 'old'} comment: {comment.strip()}")] if comment.strip() else []
        for name, (old, new, comments) in values.items():
            before, after = [v for v in dict.fromkeys(old) if v not in new], [v for v in dict.fromkeys(new) if v not in old]
            beside = [text for value, text in comments if value in before + after]
            if before and after:
                rows.append((not beside, shorten(f"- {file['file']}: {name}: {' and '.join(before)} -> {' and '.join(after)}"
                                                   + (f"  ({'; '.join(beside)})" if beside else ""), 400)))
    rows.sort(key=lambda row: row[0])
    lines = [text for _, text in rows[:most]]
    return lines + ([f"[CUT: {len(rows) - most} more changed settings]"] if len(rows) > most else [])


# Files that rarely explain an incident. They are shown last, and only if there is room.
LESS_LIKELY = re.compile(r"(^|/)(tests?|\.?fixtures|docs?)[/.]|\.(md|rst|txt|lock|svg|png|po)$|package-lock|package\.json$|/i18n/|staging", re.IGNORECASE)


def share_out(files, room):
    """How many characters each file may use. Small files get all they need, and leave the rest to bigger ones."""
    allowed = {}
    for group in ([f for f in files if not LESS_LIKELY.search(f["file"])], [f for f in files if LESS_LIKELY.search(f["file"])]):
        waiting = sorted(group, key=lambda f: len(f["code"]))
        for position, file in enumerate(waiting):
            allowed[file["file"]] = min(len(file["code"]), room // (len(waiting) - position))
            room -= allowed[file["file"]]
    return allowed


@tool("What exactly did one change do?")
def read_change(context, asked: ReadChange):
    gerrit = Gerrit(context.http)
    change = gerrit.change(asked.number)
    if gerrit_time(change["created"]) > context.as_of:
        raise ToolError(f"Change {asked.number} did not exist yet at {context.as_of:%Y-%m-%d %H:%M} UTC")
    visible = [r for r in change["revisions"].values() if gerrit_time(r["created"]) <= context.as_of]
    latest = max(visible, key=lambda r: r["_number"])
    merged = gerrit_time(change.get("submitted"))
    merged = merged if merged and merged <= context.as_of else None
    files = split_patch(gerrit.patch(asked.number, latest["_number"]))
    names = [f["file"] for f in files]
    if asked.file and asked.file not in names:
        raise ToolError(f"Change {asked.number} has no file with that name. Its files: {', '.join(names[:60])}")

    state = f"merged {merged:%Y-%m-%d %H:%M} UTC. It may have gone live later" if merged else "not merged at this time"
    lines = [f"Change {asked.number} in {change['project']}, {state}", ""]
    if asked.file or asked.word:
        lines += [f"About: {shorten(latest['commit']['message'], 400)}", ""]
        if asked.file and len(names) > 1:
            others = [f"{f['file']} (+{f['added']} -{f['removed']})" for f in files if f["file"] != asked.file]
            lines += [f"You asked for one file. NOT SHOWN, but also changed: {shorten('; '.join(others), 1500)}", ""]
        files = [f for f in files if asked.file in (None, f["file"])]
    else:
        lines += [shorten(latest["commit"]["message"], 1500), ""]
    complete = True
    MOVED = ("{n} lines were only moved from one place to another and are left out. A moved line can still matter, because it may now "
             "belong to another section. To see them, ask with file=<full name>.")
    if asked.word:
        everywhere, _ = really_changed(files)
        all_lines, found = ([(f["file"], line) for f in group for line in f["code"].split("\n") if line[:1] in ("+", "-") and
                             asked.word.lower() in line.lower()] for group in (files, everywhere))
        found.sort(key=lambda pair: bool(LESS_LIKELY.search(pair[0])))
        lines += [f"Changed lines with '{asked.word}': {len(found)}", *(shorten(f"{name}: {line}", 300) for name, line in found[:60])]
        if len(all_lines) > len(found):
            lines.append(MOVED.format(n=(len(all_lines) - len(found)) // 2))
        if len(found) > 60:
            complete = False
            lines.append(f"[CUT: {len(found) - 60} more lines are not shown. Search for a more exact word]")
    else:
        settings = changed_settings(files)
        if settings:
            lines += ["Settings that got another value (old -> new). A name can be used in more than one place, so check it below:", *settings, ""]
        if not asked.file and sum(len(f["code"]) for f in files) > CODE_LIMIT:
            files, moved = really_changed(files)  # too much to show in full, so show only what is really different
            lines += [MOVED.format(n=moved), ""] if moved else []
            only_moved = [f["file"] for f in files if not f["code"]]
            lines += [f"Files with only moved lines: {shorten(', '.join(only_moved), 800)}", ""] if only_moved else []
            files = [f for f in files if f["code"]]
        room = share_out(files, 12000 if asked.file else CODE_LIMIT)
        hidden = []
        for f in sorted(files, key=lambda f: bool(LESS_LIKELY.search(f["file"]))):
            allowed, size = room[f["file"]], len(f["code"])
            title = f"File {f['file']} (+{f['added']} -{f['removed']})"
            if allowed < size and allowed < 200:
                hidden.append(title)
                continue
            lines.append(f"{title}:\n{f['code'] if allowed >= size else f['code'][:allowed].rstrip()}")
            if allowed < size:
                lines.append(f"[CUT: {size - allowed:,} of {size:,} characters of this file are not shown]")
            complete = complete and allowed >= size
        if hidden:
            complete = False
            lines.append(f"NOT SHOWN: {shorten('; '.join(hidden), 1500)}")
        if not complete and not asked.file:
            lines.append("To see what is missing, ask again with file=<full name>, or with word=<a word> to search every file.")
    return [Evidence(source="code change", happened_at=merged, link=f"{GERRIT}/{asked.number}", quality="complete" if complete else "partial",
                     data={"project": change["project"], "files": names[:100]}, summary=shorten("\n".join(lines), 13500))]
