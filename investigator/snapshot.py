"""The standard tests, done before any AI thinks: is the service healthy, since when, and what changed?

No AI and no guessing about causes. It finds the service that the ticket is about, reads the same few
vital signs for every service, collects what went live, and puts everything on one timeline.
"""
import math
import re
from datetime import datetime, timedelta, timezone

import httpx
from pydantic import Field

from .sources import CALLS, DEFAULT_SOURCE, GRAFANA, AlarmLog, Metrics, SourceError, gerrit_time
from .tools import (AT_THE_TOP, GERRIT, NEARLY_ALL, REAL_DISK, Arguments, DeploymentLog, Evidence, Gerrit, Name, Project, ToolError, When, describe_alarm, group_alarms, names_any, number,
                    selector, shorten, tidy_log, tool)

PROJECTS = ("operations/deployment-charts", "operations/puppet", "operations/mediawiki-config")
DAYS = 30
MOST_ROWS = 40  # of the log, and of the merged changes, on one map


def failed_calls(chosen, window):
    """For every service that this one calls: the share of the calls that came back as 5xx. A service without failures counts as 0."""
    def total(more=""):
        return f"sum by (envoy_cluster_name) (increase(envoy_cluster_upstream_rq_xx{{{chosen},{CALLS}{more}}}[{window}]))"
    failed = total(',envoy_response_code_class="5"')
    return f"100 * ({failed} or 0 * {total()}) / {total()}"


def per_hour(measurement, more=""):
    return lambda chosen, window, hours: f"sum by (site) (increase({measurement}{{{chosen}{more}}}[{window}])) / {hours}"


FAILED_CALLS = "Failed calls to"  # the only sign that is split by the other service, and not by site

# The vital signs: (name, unit, measurements it needs, how to ask for it). Add one line to add a sign.
SIGNS = [
    ("Failed requests", "% of requests", ("envoy_http_downstream_rq_xx", "envoy_http_downstream_rq_total"),
     lambda c, w, h: f'100 * sum by (site) (increase(envoy_http_downstream_rq_xx{{{c},envoy_response_code_class="5"}}[{w}])) '
                     f"/ sum by (site) (increase(envoy_http_downstream_rq_total{{{c}}}[{w}]))"),
    ("Requests", "per hour", ("envoy_http_downstream_rq_total",), per_hour("envoy_http_downstream_rq_total")),
    (FAILED_CALLS, "% of the calls to it", ("envoy_cluster_upstream_rq_xx",), lambda c, w, h: failed_calls(c, w)),
    ("Copies of the service that are down", "copies", ("kube_deployment_status_replicas_unavailable",),
     lambda c, w, h: f"sum by (site) (kube_deployment_status_replicas_unavailable{{{c}}})"),
    ("Restarts", "per hour", ("kube_pod_container_status_restarts_total",), per_hour("kube_pod_container_status_restarts_total")),
    ("Copies whose last stop was for lack of memory", "% of the copies",
     ("kube_pod_container_status_last_terminated_reason", "kube_pod_container_status_restarts_total"),
     lambda c, w, h: f'100 * max by (site) (sum by (site, container) (kube_pod_container_status_last_terminated_reason{{{c},reason="OOMKilled"}}) '
                     f"/ count by (site, container) (kube_pod_container_status_restarts_total{{{c}}}))"),
    ("Memory of the fullest container", "% of the memory limit", ("container_memory_working_set_bytes", "kube_pod_container_resource_limits"),
     lambda c, w, h: f"100 * max by (site) (container_memory_working_set_bytes{{{c}}}) "
                     f'/ max by (site) (kube_pod_container_resource_limits{{{c},resource="memory"}})'),
    ("CPU held back by its limit", "times per hour", ("container_cpu_cfs_throttled_periods_total",),
     per_hour("container_cpu_cfs_throttled_periods_total")),
    ("Free disk space", "% of the disk", ("node_filesystem_avail_bytes",),
     lambda c, w, h: f"100 * min by (mountpoint) (node_filesystem_avail_bytes{{{c},{REAL_DISK}}}) "
                     f"/ max by (mountpoint) (node_filesystem_size_bytes{{{c},{REAL_DISK}}})"),
    ("Free memory of the server", "MB", ("node_memory_MemAvailable_bytes",),
     lambda c, w, h: f"min by (instance) (node_memory_MemAvailable_bytes{{{c}}}) / 1048576"),
    ("Server load", "", ("node_load1",), lambda c, w, h: f"max by (instance) (node_load1{{{c}}})"),
    ("Database connections", "", ("mysql_global_status_threads_connected",),
     lambda c, w, h: f"max by (instance) (mysql_global_status_threads_connected{{{c}}})"),
    ("Database copy is behind", "seconds", ("mysql_slave_status_seconds_behind_master",),
     lambda c, w, h: f"max by (instance) (mysql_slave_status_seconds_behind_master{{{c}}})"),
]

FULL_FROM = {"Copies whose last stop was for lack of memory": 100 * NEARLY_ALL, "Memory of the fullest container": 97}  # percent

# ---------------------------------------------------------------- Which service is it?

# Words that say nothing about the service. "mediawiki" is here because almost every ticket has it.
COMMON = {"wikimedia", "wikipedia", "mediawiki", "http", "https", "www", "org", "net", "wmnet", "error", "errors", "failed", "failure", "status",
          "code", "line", "file", "main", "process", "service", "server", "wrong", "response", "request", "since", "from", "with", "that",
          "this", "have", "been", "giving", "tool", "running", "exited", "exiting", "exception", "critical", "uncaught", "initial", "path",
          "removed", "fetch", "client", "page", "when", "after", "does", "will", "user", "users", "backend", "production", "help"}


def ticket_words(text):
    """The words of a ticket, with how much each one counts: a web address says most, then the title, then the rest."""
    title, _, body = text.partition("\n")
    words = {}
    for weight, part in ((1, body), (2, title), (8, " ".join(re.findall(r"https?://([^/\s]+)", text)))):
        for word in re.findall(r"[a-z][a-z0-9]{3,}", part.lower()):
            stem = word.rstrip("s")  # so that "change" and "changes" count once
            if word not in COMMON:
                words[stem] = max(weight, words.get(stem, 0))
    return words


def rank_services(text, names):
    """Service names that share words with the ticket, best first, as (name, points, words).
    A rare word counts more than one that is in many names, and so does a word that is most of the name."""
    points = {}
    for word, weight in ticket_words(text).items():
        found = [n for n in names if word in n.lower()]
        for name in found:
            score, shared = points.get(name, (0, []))
            points[name] = (score + weight * len(word) / len(name) / math.sqrt(len(found)), shared + [word])
    ranked = sorted(points.items(), key=lambda p: (-p[1][0], len(p[0]), p[0]))
    return [(name, round(score, 3), words) for name, (score, words) in ranked[:12]]


SERVER = re.compile(r"\b[a-z][a-z-]*[a-z]\d{4}\b")  # Wikimedia servers have names such as db1206 and gerrit2003


def ticket_servers(text):
    """Servers that the ticket is about: named in the title, or more than once. One mention can be a detail in a pasted log."""
    title, found = text.partition("\n")[0].lower(), SERVER.findall(text.lower())
    return sorted({s for s in found if s in title or found.count(s) > 1}, key=lambda s: (s not in title, -found.count(s), s))


def words_for(name):
    """What to look for in the log and in the code. For a server also its group, because a change for all
    gerrit servers says 'gerrit' and not 'gerrit2003'."""
    group = re.sub(r"\d{4}$", "", name).strip("-")
    return [name, group] if SERVER.fullmatch(name) and len(group) >= 4 else [name]


SURE = 0.7  # points. Below this, the word is a common one, or only a small part of the name, such as "script" in "mw-script"


SURE_FOR_A_BUG = 2.5  # a bug report is about code, and code is full of words such as "edit" and "check"
BUG_FORM = re.compile(r"steps to (replicate|reproduce)", re.IGNORECASE)  # Phabricator's form for bugs asks for this


def clear_matches(candidates, text=""):
    """The names that fit well enough to make a map of. A map of the wrong service costs money and points the wrong way."""
    needed = SURE_FOR_A_BUG if BUG_FORM.search(text) else SURE
    return [name for name, points, *_ in candidates if points >= needed]


def find_candidates(context, text):
    """What the ticket is about, best first, as (name, points, words). A server that is measured goes before any service."""
    metrics = Metrics(context.http, context.as_of)
    servers = [(s, 100.0, [s]) for s in ticket_servers(text)[:3] if metrics.available(selector("instance", s))]
    if servers:
        return servers
    names = {n for label in ("app", "namespace") for n in metrics.names(label) if len(n) < 60}
    return rank_services(text, sorted(names))


# ---------------------------------------------------------------- The vital signs

def short_time(text):
    return text[5:]  # "2026-05-08 07:58" -> "05-08 07:58"


def clear_levels(levels, top):
    """Leaves out changes that say nothing: from almost nothing to almost nothing, compared with the highest level of this sign."""
    kept = [levels[0]]
    for level in levels[1:]:
        if max(level["average"], kept[-1]["average"]) >= 0.05 * top:
            kept.append(level)
    return kept


def slow_change(points, when, before, after):
    """(first, last) moment of a change that took more than half a day, or None if it was quick.
    It walks away from the change, both ways, until the line is back at its old and at its new level."""
    moments = [datetime.fromtimestamp(t, timezone.utc) for t, _ in points]
    middle = min(range(len(points)), key=lambda i: abs(moments[i] - when))
    left, right, step = middle, middle, after - before
    while left > 0 and (points[left][1] - before) / step > 0.2:
        left -= 1
    while right < len(points) - 1 and (points[right][1] - before) / step < 0.8:
        right += 1
    return (moments[left], moments[right]) if timedelta(hours=12) < moments[right] - moments[left] < timedelta(days=5) else None


def told(levels):
    """A line in words: 'about 19, then about 59 from 05-08 07:58'."""
    return f"about {number(levels[0]['average'])}" + "".join(
        f", then about {number(p['average'])} from {short_time(p['from'])}" for p in levels[1:])


def read_signs(context, service):
    """Every vital sign that exists for this service, over the last 30 days and the last 24 hours."""
    metrics = Metrics(context.http, context.as_of)
    has = {label: metrics.available(selector(label, service)) for label in ("namespace", "app", "instance")}
    signs, missing = [], []
    for name, unit, needs, query in SIGNS:
        label = next((lab for lab, found in has.items() if all(n in found for n in needs)), None)
        if not label:
            missing.append(name)
            continue
        chosen, where = selector(label, service), {}
        try:
            for period, days, window, hours in (("month", DAYS, "6h", 6), ("day", 1, "1h", 1)):
                for series in metrics.read(query(chosen, window, hours), days, keep_points=True)["series"]:
                    place = next(iter(series["labels"].values()), "all")
                    where.setdefault(place, {})[period] = {k: series[k] for k in ("average", "last", "highest", "highest_at", "levels", "points")}
        except (SourceError, httpx.HTTPError) as error:
            missing.append(f"{name} (could not be read: {str(error)[:80]})")
            continue
        where = {place: found for place, found in where.items() if {"month", "day"} <= set(found)}
        if where:
            top = max(level["average"] for found in where.values() for p in ("month", "day") for level in found[p]["levels"])
            for found in where.values():
                for period in ("month", "day"):
                    found[period]["levels"] = clear_levels(found[period]["levels"], top)
            signs.append({"name": name, "unit": unit, "where": where})
        else:
            missing.append(name)
    return signs, missing


def at(sign, place):
    return f"{sign['name']} {place}" if sign["name"] == FAILED_CALLS else f"{sign['name']} in {place}"


def compare_places(sign):
    """One sentence if one site is very different from the other, or None. A difference is a clue."""
    if sign["name"] == FAILED_CALLS:
        return None  # these are different services, not two sites of one
    last = sorted(((found["day"]["average"], place) for place, found in sign["where"].items()), reverse=True)
    if len(last) < 2 or not all(place.isalpha() for _, place in last) or last[0][0] < 1 or last[0][0] < 3 * last[-1][0]:
        return None
    (high, one), (low, other) = last[0], last[-1]
    times = f"{number(high / low)} times" if low > 0.01 * high else "far more than"
    return f"In the last 24 hours, {one} had {times} {other}"


# ---------------------------------------------------------------- What changed

def read_changes(context, service):
    """What went live, and what was merged, with this service in its text.
    Returns (deployments, everything else in the log, merges, problems)."""
    start, deployments, others, merges, problems = context.as_of - timedelta(days=DAYS), [], [], [], []
    words = words_for(service)
    try:
        entries, complete = DeploymentLog(context.http).between(start, context.as_of)
        deployments = tidy_log(e for e in entries if names_any(e[1], words))
        others = [e for e in entries if not names_any(e[1], words)]
        if not complete:
            problems.append("Part of the deployment log could not be read")
    except (SourceError, httpx.HTTPError) as error:
        problems.append(f"The deployment log could not be read: {str(error)[:100]}")
    for project in PROJECTS:
        try:
            rows, complete = Gerrit(context.http).merged(project, start, context.as_of, words)
            merges += [(gerrit_time(r["submitted"]), r["_number"], project, r["subject"]) for r in rows]
            if not complete:
                problems.append(f"{project} has more changes than were read")
        except (SourceError, httpx.HTTPError) as error:
            problems.append(f"{project} could not be read: {str(error)[:100]}")
    merges = sorted(merges)
    for name, rows in (("log entries", deployments), ("merged changes", merges)):
        if len(rows) > MOST_ROWS:
            problems.append(f"Only the newest {MOST_ROWS} of {len(rows)} {name} are shown. Use the search tools for the earlier ones")
            del rows[:-MOST_ROWS]
    return deployments, others, merges, problems


def neighbours(context, service):
    """How much this service calls the others, and which services call this one, in the last 24 hours."""
    metrics, lines = Metrics(context.http, context.as_of), []
    for title, by, asked in ((f"Calls that {service} made to", "envoy_cluster_name", [f'{label}="{service}",{CALLS}' for label in ("app", "namespace")]),
                             (f"Calls that {service} got from", "app", [f'envoy_cluster_name="{service}",app!="{service}"'])):
        for chosen in asked:
            rows = metrics._now(DEFAULT_SOURCE, f"topk(10, sum by ({by}) (increase(envoy_cluster_upstream_rq_xx{{{chosen}}}[1d])))")
            found = sorted(((float(r["value"][1]), r["metric"].get(by)) for r in rows if r["metric"].get(by)), reverse=True)
            if found:
                lines.append(f"{title}, last 24 hours: " + ", ".join(f"{name} {number(count)}" for count, name in found))
                break
    return lines


MANY_TIMES, MOST_ALARMS = 10, 10  # an alarm that began more often than this in 30 days would fill the timeline


def read_alarms(context, service, opened):
    """Wikimedia's own alarms: those that name this service, and those that were new just before the ticket.
    Returns (evidence, events for the timeline)."""
    log, start, problems, events = AlarmLog(context.http), context.as_of - timedelta(days=DAYS), [], []
    lines, complete = log.between(start, context.as_of, words_for(service))
    groups = group_alarms(lines)
    text = [f"Alarms of Wikimedia's own monitoring that name {' or '.join(words_for(service))}, {start:%Y-%m-%d} to {context.as_of:%Y-%m-%d %H:%M} UTC:"]
    text += [describe_alarm(g) for g in groups[-MOST_ALARMS:]]
    if len(groups) > MOST_ALARMS:
        problems.append(f"{len(groups) - MOST_ALARMS} more alarms that began earlier are not shown. Use search_alarms to see them")
    if groups:
        text.append("An alarm that goes off again and again is either a long problem or a noisy alarm. The vital signs can tell which.")
    elif log.has_lines(start, context.as_of):
        text.append("- none. This does not mean that it is healthy: there may be no alarm for it, or the alarm does not name it")
    else:
        text.append("- not known: the alarm log holds nothing for this period. This is not a sign of health")
        problems.append("No alarms could be seen, so do not conclude anything from their absence")
    if not complete:
        problems.append("There were more messages than could be read, so the oldest are missing")
    for g in groups:
        if len(g["times"]) <= MANY_TIMES:
            events += [(first, "ALARM", f"{g['name']}: {shorten(g['detail'], 160)}") for first, _ in g["times"] if first - start > timedelta(hours=12)]
        else:  # one line for all of them, because an alarm that comes back so often can be the most important one
            events.append((g["times"][-1][0], "ALARM", f"{g['name']}, for the {len(g['times'])}th time since {g['times'][0][0]:%m-%d %H:%M}: {shorten(g['detail'], 160)}"))

    # Some alarms are always on. So the hours before the ticket are compared with the same hours a day and a week before.
    end = min(opened + timedelta(minutes=10), context.as_of)
    begin = min(opened, context.as_of) - timedelta(hours=3)
    now, whole = log.between(begin, end)
    usual = {}
    for days in (1, 7):
        earlier, all_read = log.between(begin - timedelta(days=days), end - timedelta(days=days))
        usual |= {g["name"]: 1 for g in group_alarms(earlier)}
        whole = whole and all_read
        if now and not earlier:
            problems.append(f"There are no alarms to compare with from {days} day{'s' if days > 1 else ''} before, so some that look new may be usual")
    around = group_alarms(now)
    listed = {g["name"] for g in groups[-MOST_ALARMS:]}
    new = [g for g in around if g["name"] not in usual and g["name"] not in listed]
    text += ["", f"Alarms of ANY service, {begin:%m-%d %H:%M} to {end:%m-%d %H:%M}, that are not in the list above and whose name did not go off in the same hours one day and one week before. "
                 "Most have nothing to do with this ticket, but a wide problem shows up here:"]
    text += [describe_alarm(g) for g in new[-MOST_ALARMS:]] or ["- none" if now or log.has_lines(begin - timedelta(days=1), end) else
                                                                "- not known: the alarm log holds nothing for this time. It only goes back about half a year"]
    if len(new) > MOST_ALARMS:
        problems.append(f"{len(new) - MOST_ALARMS} more new alarms are not shown. Use search_alarms without words for these hours")
    same = [g["name"] for g in around if g["name"] in usual and g["name"] not in listed]
    text += [f"Also went off, but they did then too: {shorten(', '.join(same), 600)}"] if same else []
    if not whole:
        problems.append("Not every message of these hours could be read")
    text += [f"Warning: {p}" for p in problems]
    return Evidence(source="alarms", summary=shorten("\n".join(text), 13500), link=GRAFANA, quality="partial" if problems else "complete" if groups or new else "empty"), events


def timeline(signs, deployments, merges, opened, alarms=()):
    """Everything in the order it happened, so that a change can be seen next to what followed it."""
    events = [(opened, "TICKET", "The ticket was written")]
    for sign in signs:
        top = max(level["average"] for found in sign["where"].values() for period in ("month", "day") for level in found[period]["levels"])
        for place, found in sign["where"].items():
            seen = []
            for period in ("day", "month"):  # the last day is more exact, so it goes first
                levels = found[period]["levels"]
                for before, after in zip(levels, levels[1:]):
                    when = datetime.fromisoformat(after["from"]).replace(tzinfo=timezone.utc)
                    high, low = max(before["average"], after["average"]), min(before["average"], after["average"])
                    if period == "day" and when - datetime.fromisoformat(levels[0]["from"]).replace(tzinfo=timezone.utc) < timedelta(hours=3):
                        continue  # too close to the edge to know what is normal
                    # Only clear changes, and not a change of almost nothing to almost nothing.
                    if number(before["average"]) == number(after["average"]) or high < 1.4 * low or high < 0.1 * top or any(abs(when - s) < timedelta(hours=18) for s in seen):
                        continue
                    seen.append(when)
                    word = "rose" if after["average"] > before["average"] else "fell"
                    slow = slow_change(found[period]["points"], when, before["average"], after["average"]) if period == "month" else None
                    if slow:
                        when, word = slow[0], f"{word} slowly until {slow[1]:%m-%d %H:%M},"
                    events.append((when, "SIGN", f"{at(sign, place)} {word} from about {number(before['average'])} to about "
                                                 f"{number(after['average'])} {sign['unit']}"))
    events += [(when, "LIVE", shorten(text, 200)) for when, text in deployments]
    events += [(when, "MERGED", f"change {num} in {project}: {shorten(title, 120)}") for when, num, project, title in merges]
    return sorted([*events, *alarms])


# Log entries that name another service, a server or a database. They are far less likely to touch our service.
ABOUT_SOMETHING_ELSE = re.compile(r"helmfile\.d/[\w-]*services/|on namespace '|Cookbook sre\.(?:mysql|ganeti|hosts)|dbctl|\b[a-z-]+\d{4}\b(?!:)|drop .*tables", re.IGNORECASE)


def also_live(events, others, as_of, most=14):
    """What else went live shortly before the health changed in the last day. It does not name the service, so it may be unrelated.
    General actions come first. Returns (those, how many entries were about something else)."""
    moments = [when for when, kind, _ in events if kind == "SIGN" and as_of - when < timedelta(days=1)]
    near = [e for e in others if any(timedelta(minutes=-20) <= m - e[0] <= timedelta(minutes=60) for m in moments)]
    general = [e for e in near if not ABOUT_SOMETHING_ELSE.search(e[1].split(": ", 1)[-1])]
    return tidy_log(general)[-most:], len(tidy_log(near)) - len(tidy_log(general)[-most:])


# ---------------------------------------------------------------- Together

class TakeSnapshot(Arguments):
    service: Name = Field(description="Name of the service or server, as it is called in the metrics")


@tool("The standard tests of one service: vital signs, what changed, and everything on one timeline")
def take_snapshot(context, asked: TakeSnapshot):
    service, opened = asked.service, context.opened or context.as_of
    signs, missing = read_signs(context, service)
    deployments, others, merges, problems = read_changes(context, service)
    try:
        alarms, alarm_events = read_alarms(context, service, opened)
    except (SourceError, httpx.HTTPError) as error:
        alarms, alarm_events = Evidence(source="alarms", quality="partial", summary="The alarms could not be read, so nothing is known about them: "
                                        f"{str(error)[:200]}"), []
    events = timeline(signs, deployments, merges, opened, alarm_events)

    lines = [f"Vital signs of {service}, up to {context.as_of:%Y-%m-%d %H:%M} UTC:"]
    for sign in signs:
        title = f"{FAILED_CALLS} other services, both sites together" if sign["name"] == FAILED_CALLS else sign["name"]
        lines.append(f"\n{title} ({sign['unit']})" if sign["unit"] else f"\n{title}")
        for place, found in sign["where"].items():
            lines.append(f"- {place}: now {number(found['day']['last'])}. Last 24 hours: {told(found['day']['levels'])}. "
                         f"Last {DAYS} days: {told(found['month']['levels'])}. Highest {number(found['month']['highest'])} "
                         f"on {short_time(found['month']['highest_at'])}"
                         + (AT_THE_TOP if found["day"]["average"] >= FULL_FROM.get(sign["name"], math.inf) else ""))
        difference = compare_places(sign)
        if difference:
            lines.append(f"- {difference}")
    try:
        lines += ["", *near] if (near := neighbours(context, service)) else ["", "Not known: which services it calls, and which services call it"]
    except (SourceError, httpx.HTTPError) as error:
        lines += ["", f"Which services it calls could not be read: {str(error)[:80]}"]
    missing = ["Failed calls to other services" + m.removeprefix(FAILED_CALLS) if m.startswith(FAILED_CALLS) else m for m in missing]
    if missing:
        lines.append(f"\nNot measured for this service: {', '.join(missing)}")
    health = Evidence(source="vital signs", summary=shorten("\n".join(lines), 13000), quality="complete" if signs else "empty",
                      data={"service": service, "signs": signs})

    words = {"TICKET": "TICKET ", "SIGN": "HEALTH ", "ALARM": "ALARM  ", "LIVE": "LIVE   ", "MERGED": "MERGED "}
    story = [f"What happened around {service} in the last {DAYS} days, in order (UTC). Things that happen close together are not "
             "proof that one caused the other. ALARM means that monitoring began to warn, MERGED means accepted into the code, LIVE means used in production:"]
    story += [f"{when:%m-%d %H:%M}  {words[kind]} {text}" for when, kind, text in events]
    near, more = also_live(events, others, context.as_of)
    if near:
        story += ["", "Also live from one hour before the health changes of the last day. These entries do not name this service. Most are "
                  "unrelated, but a general action can still touch it:"]
        story += [f"{when:%m-%d %H:%M}  {shorten(text, 170)}" for when, text in near]
        story += [f"Left out: {more} entries that name another service, server or database. Use search_deployments to see them"] if more else []
    story += [f"Warning: {p}" for p in problems]
    return [health, Evidence(source="timeline", summary=shorten("\n".join(story), 13000), quality="partial" if problems else "complete",
                             data={"events": [[f"{w:%Y-%m-%d %H:%M}", kind, text] for w, kind, text in events]}), alarms]


# ---------------------------------------------------------------- What was inside one deployment?

class ExplainDeployment(Arguments):
    service: Name = Field(description="Name of the service, as in the deployment log")
    when: When = Field(description="Time of the deployment, YYYY-MM-DD HH:MM, as shown in the map or by search_deployments")
    project: Project = Field("operations/deployment-charts", description="Gerrit project that holds the settings of this service")


def same_action(text):
    """What was deployed and where, without who did it and how often: 'helmfile [eqiad] helmfile.d/services/x'."""
    found = re.search(r"helmfile \[[^\]]*\] \S+?(?=:|\s|$)", text)
    return found[0] if found else re.sub(r"^\S+: | \[\d+ entries.*$", "", text)


@tool("Which code changes went live in one deployment, compared with the deployment before it?")
def explain_deployment(context, asked: ExplainDeployment):
    try:
        moment = datetime.fromisoformat(asked.when).replace(tzinfo=timezone.utc)
    except ValueError as error:
        raise ToolError(f"Not a real date: {error}") from error
    if moment > context.as_of:
        raise ToolError(f"That is in the future. The time now is {context.as_of:%Y-%m-%d %H:%M} UTC")
    first = moment - timedelta(days=45)
    entries, _ = DeploymentLog(context.http).between(first, min(moment + timedelta(minutes=30), context.as_of))
    live = tidy_log(e for e in entries if asked.service.lower() in e[1].lower())
    if not live:
        raise ToolError(f"The log has no deployment that names {asked.service} in the 45 days before {asked.when}")
    this = min(live, key=lambda e: abs(e[0] - moment))
    if abs(this[0] - moment) > timedelta(minutes=30):
        raise ToolError(f"No deployment of {asked.service} near {asked.when}. The closest was at {this[0]:%Y-%m-%d %H:%M}: {this[1]}")
    before = [e for e in live if e[0] < this[0] and same_action(e[1]) == same_action(this[1])]
    start = before[-1][0] if before else first
    rows, complete = Gerrit(context.http).merged(asked.project, start, this[0], [asked.service])
    lines = [f"Deployment: {this[0]:%Y-%m-%d %H:%M} {this[1]}",
             f"The one before it, same place: {before[-1][0]:%Y-%m-%d %H:%M} {before[-1][1]}" if before else
             "No earlier deployment to the same place was found in the 45 days before it, so this list may be longer than what went live",
             f"Changes in {asked.project} that name {asked.service} and were merged between the two, so they probably went live here "
             "for the first time:"]
    lines += [f"- {gerrit_time(r['submitted']):%Y-%m-%d %H:%M} {r['_number']}: {r['subject']}" for r in sorted(rows, key=lambda r: r["submitted"])]
    lines += [] if rows else ["- none. It may have repeated the same version, or used changes that do not name the service"]
    return [Evidence(source="deployment", happened_at=this[0], summary=shorten("\n".join(lines), 6000), link=GERRIT,
                     quality="complete" if complete and before else "partial")]
