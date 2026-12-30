# AI Incident Investigator

Takes a Wikimedia incident ticket, decides which systems could explain it, collects evidence
from them and writes a first investigation. A later run of the same ticket is a re-check that
builds on the earlier report.

## Setup (Mac, Python 3.10 or newer)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cp env.example .env          # then fill it in, and never commit it
    python -m investigator setup

## Run

    python -m unittest discover tests
    python -m investigator rehearse T427839 "2026-06-01 18:17"      # free, no AI
    python -m investigator report T427839                           # free
    python -m investigator investigate T427839 "2026-06-01 18:17"   # paid, asks you first
    python -m investigator tools
    python -m investigator ask T427839 "2026-06-01 18:17" read_ticket

## Online version: web API and MCP

One server with two doors to the same tools. Every request needs the `SERVER_TOKEN`, and a paid run needs an OpenAI key
that is typed in for that run. The key stays in memory and is never saved.

    python -m investigator serve          # then open http://localhost:8000/docs

- `/` is the website: a list of investigations with their evidence. Everyone can read it, but it only shows what you put there: runs that you
  choose under "All runs" in the admin app, runs started on the website, and reports that Claude Code saved with `save_report`.
- `/tools` and `/investigations` are a normal web API.
- `/mcp` is for AI assistants (Model Context Protocol). With Claude Code:

      claude mcp add --transport http incidents https://YOUR-APP.onrender.com/mcp --header "Authorization: Bearer YOUR_TOKEN"

- Without a server, an assistant on the same computer can start the tools itself:

      claude mcp add incidents -- /full/path/.venv/bin/python -m investigator mcp

`render.yaml` puts it on Render. The free plan sleeps after 15 quiet minutes and forgets its files, so reports are kept in the database.

## Admin app

    streamlit run admin.py

**Snapshot** does the standard tests of a service without AI: vital signs, what changed, and one timeline.
**Exam** runs the tickets of `exam.json` one after another. What the engineers found is in `answers/`, which no run ever reads.
**One run** starts the AI, shows every step and each prompt, and can stop it. It only opens on this computer.
Every run, from the app or the command line, is kept in `data/runs` with its prompts, answers, tokens and
cost. "All runs" compares them. Look there before you pay for another run.

## Try one tool by hand

Open `tools_lab.ipynb` to run each tool and compare the raw reply with what the AI gets. Free.

## Tracing (optional)

Put your Langfuse keys in `.env` (Langfuse: Settings, API Keys) and every `investigate` run
becomes one trace: each question, tool call and AI call, with tokens and cost. Runs of the same
ticket share a session. Prompts, evidence and reports are sent to Langfuse. Your keys and any
email addresses are taken out first. Without Langfuse keys, nothing is sent.

## How it works

    ticket -> map (our code) -> investigator <-> tools -> writer -> checker

## The code

| File | Job | Change it when |
|---|---|---|
| `agent.py` | The flow: map, investigate, write, check. And when the investigator may stop | The rules of an investigation change |
| `prompts.py` | What the AI is told, and the forms it fills in | You want it to think differently |
| `model.py` | The AI model | Almost never: change `AI_MODEL` in `.env` instead |
| `sources.py` | Talks to Wikimedia: tickets, code, deployment log, metrics | You investigate another company |
| `tools.py` | The questions the agent can ask, one function each | You want a new question |
| `gateway.py` | The guard: checks, limits, caches and saves every call | The rules change |
| `storage.py` | The case file, behind one set of methods | You change database |
| `tracing.py` | Sends each run to Langfuse, if you want that | You trace something new, or hide more |
| `__main__.py` | Command line | You add a command |
| `snapshot.py` | The standard tests before any AI thinks | You want another vital sign |
| `watch.py` | Records a run while it works, and can stop it | You want to show something new |
| `../admin.py` | The admin app, screens only | The screens change |

## Rules

- Nothing after the time limit is ever shown to the agent, so past incidents can be replayed fairly.
- The map is made by our code, without AI. It only helps to choose a direction and may be wrong.
- The investigator must find its own proof. A conclusion is sent back if it only repeats the map, if it did not look at metrics and
  changes itself, if one of the five questions has no answer, or if no theory was put to the test.
- A cause that only rests on the ticket and the map can never get more than low confidence.
- Tools only read. The agent never sees keys, and cannot change its ticket or time limit.
- `answers/` holds the solutions, for scoring only. The agent must never read it.
- Every claim in a report must cite evidence. A second AI reviews the draft, and code removes what is not supported.
- Only `investigate` and a "GPT, paid" run in the admin app can spend money, and a person must agree every time.
- A run stops at 20 tool calls or $0.05. All runs together stop at $1.00.
  Change `MAX_STEPS`, `MAX_COST` and `MAX_TOTAL` in `.env`.
