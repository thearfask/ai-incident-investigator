# AI Incident Investigator

When a system breaks, an engineer opens dashboards, deployment logs and code changes one by one to find out what happened.
This project tries to help with that first hour. Give it a [Wikimedia](https://phabricator.wikimedia.org) incident ticket: an AI decides which systems to
check, collects live evidence, and writes a first investigation where every fact links to its proof.

**Live: [incident-investigator-1ruu.onrender.com](https://incident-investigator-1ruu.onrender.com)** (free server, so the first visit can take a minute)

![Past investigations on the website](docs/website.png)

It does not replace the engineer. It hands over what is broken, since when, what changed before it, and what to check next.
A cause is a bonus, and it always says how sure it is.

## What you can do

| Where | What | Costs |
|---|---|---|
| Past investigations | Read reports and open the evidence behind each sentence | Free |
| Chat | Ask about one investigation. The AI answers from its evidence, and asks you before it checks anything new | Roughly 0.1 cent a question |
| New investigation | Start one, and follow each step while it works | About 1 cent with one investigator |
| Claude Code (MCP) | Let another AI investigate with the same tools | Your own Claude plan |

Reading is open to everyone. Chatting and starting need a server token and your own OpenAI key.

## How it works

```mermaid
flowchart LR
    T[Ticket] --> M[Map<br/>our code, no AI]
    M --> I{Investigator<br/>AI}
    I -- asks --> G[Guard<br/>checks and limits]
    G --> S[(Metrics<br/>Code changes<br/>Deployment log)]
    S -- evidence --> I
    I --> W[Writer<br/>AI]
    W --> C[Checker<br/>second AI + code]
    C --> R[Report]
    R --> D[(Postgres)]
    D <--> Chat[Chat<br/>AI]
```

1. **Map.** Our code reads the ticket, finds the service, runs standard health checks, and collects the alarms that went off. No AI, no cost.
2. **Investigate.** The AI states a theory, picks a tool to test it, reads the answer, and repeats. Our code sends it back if it wants to stop too early.
   It first decides what the ticket is. A software bug is followed into the code instead of the servers, and a plain request ends the run early.
3. **Write and check.** One AI writes the report from the evidence. A second one reviews each claim, and our code removes what the evidence contradicts.

### One investigator, or a team

You choose for each run:

- **One investigator** has all the tools and remembers everything it saw.
- **Team:** a lead without tools, and three specialists that each know one system.

| Specialist | Looks at | Tools |
|---|---|---|
| Grafana | Health, errors, restarts, memory, CPU, traffic, disks, databases, calls to other services, alarms | `find_service`, `read_metric`, `search_alarms`, `take_snapshot` |
| Gerrit | What a code or configuration change really does, old -> new, and what a file says at that moment | `search_changes`, `read_change`, `read_file` |
| Deployments | Who deployed, restarted or repaired what, and when | `search_deployments`, `explain_deployment` |

The team makes more AI calls. In the one ticket I tried with both, it cost more and was not clearly better. The test below used the single investigator.

### What it remembers

| Memory | Holds | Gone when |
|---|---|---|
| The browser page | Which chat is open for each investigation, unsent text, token and key | You refresh or close the page |
| Postgres | Reports, evidence, steps, and every chat message | You delete it |
| Raw replies of Wikimedia, in Postgres | A cache, so that a stopped run can carry on | After 2 days, the next time the database is used |

The server keeps no conversation in its own memory. It reads the chat from Postgres for every message, so a restart loses nothing that was saved.

## First small test

I tried it on six tickets that were never used while building it, replayed as if it was the moment each ticket was opened. I compared each
report with what the engineers later wrote. My own reading: four looked useful, one added little, and one pointed the wrong way. All six
together cost about 4 cents with GPT-6 Luna.

**This is not a success rate.** Six tickets are far too few, I judged them myself with the help of an AI assistant, and the same ticket can give
a different report on another run. It needs many more tickets, several runs of each, and an independent judge.

## Limits

- It only sees public data. Private logs, chats and hardware details are missing, so the real cause is sometimes out of reach.
- It can be wrong. Open the evidence before you act.
- One investigation at a time, and it runs inside the web server. If the server restarts, start the run again.
- Text in tickets is marked as evidence and never as instructions, and the tools can only read. It has not been tested against a deliberate attack.

## Safety

- **Time limit.** Nothing after the chosen moment reaches the AI, so old incidents are replayed fairly.
- **Read only.** The tools cannot change anything at Wikimedia.
- **Money.** A run stops at $0.05, a chat at $0.02, everything together at $1.00. A call that is already under way can go slightly over.
- **Keys.** A typed OpenAI key is only in memory while the AI works. It is never saved, logged or sent back.
- **Evidence.** An evidence number that does not exist is removed or marked by our code.

## Run it yourself

You need Python 3.10 or newer, a free Phabricator token, and optionally Postgres (a free Neon database is enough).

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cp env.example .env                  # fill it in, and never commit it
    python -m investigator setup

    python -m unittest discover tests    # free
    streamlit run admin.py               # the local app: runs, exams, every prompt and its cost
    python -m investigator serve         # the website, http://localhost:8000

On the command line:

    python -m investigator rehearse T427839 "2026-06-01 18:17"      # free, a script instead of AI
    python -m investigator investigate T427839 "2026-06-01 18:17"   # paid, asks you first
    python -m investigator report T427839                           # free

**Put it online:** in Render choose New, Blueprint, and this repository. `render.yaml` does the rest.

**Use it from Claude Code:**

    claude mcp add --transport http incidents https://YOUR-APP.onrender.com/mcp --header "Authorization: Bearer YOUR_TOKEN"

The web API is described at `/docs` on the server. Langfuse tracing is optional: add its keys to `.env`. Prompts and evidence then go to Langfuse,
with keys and email addresses taken out.

## The code

| File in `investigator/` | Job | Change it when |
|---|---|---|
| `agent.py` | The flow, the specialists, and when it may stop | The rules of an investigation change |
| `prompts.py` | What each AI is told, and the forms it fills in | You want it to think differently |
| `chat.py` | The conversation about a finished investigation | The chat should behave differently |
| `tools.py` | The questions that can be asked, one function each | You want a new question |
| `sources.py` | Talks to Wikimedia | You connect another company's systems |
| `snapshot.py` | The standard health checks behind the map | You want another vital sign |
| `gateway.py` | The guard: checks, limits and saves every call | The rules change |
| `storage.py` | Postgres, or memory for tests, behind the same methods | You change database |
| `server.py`, `site.html` | Web API, MCP and website | You add a page or an address |
| `watch.py` | Records a run while it works, and can stop it | You want to show something new |
| `model.py`, `tracing.py`, `__main__.py` | AI model, Langfuse, command line | Rarely |

`admin.py` is the local app. `tools_lab.ipynb` runs each tool by hand. `exam.json` lists the exam tickets.

This is a personal project. It is not made or approved by the Wikimedia Foundation.
