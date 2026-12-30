"""The chat: talk with an AI about one finished investigation.

The AI sees the report and its evidence, and answers from those. If they are not enough, it can ask for one of the tools.
It never runs a tool by itself: it says what it wants to check and why, and the engineer allows it or not.

Every message is saved, so a conversation can be opened again later. The server remembers nothing between two messages:
it reads the conversation from the database each time. What a browser holds (which conversation is open, the key) is gone after a refresh.
"""
import json
import os
import re
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from .prompts import CHAT, ChatAnswer
from .tools import TOOLS

TOOLS_OF_THE_CHAT = [name for name in TOOLS if name != "read_ticket"]
MOST_EVIDENCE = 70_000   # characters of evidence that the AI gets with every message
MOST_MESSAGES = 60
LONGEST_QUESTION = 2000
ANSWER = "answer"


class ChatError(RuntimeError):
    """Something the engineer can read and act on."""


def chat_limit():
    return float(os.environ.get("CHAT_LIMIT", 0.02))


def begin(store, view):
    """Starts a conversation about one investigation of the website."""
    row = {"id": uuid.uuid4().hex, "run_id": view["id"], "ticket": view["ticket"], "title": view["title"], "as_of": view["as_of"], "model_name": view["model_name"]}
    store.start_conversation(row)
    return row


def background(view):
    """What the AI knows at the start. It stays the same during a conversation, so that OpenAI can reuse it for a tenth of the price."""
    room = MOST_EVIDENCE // max(1, len(view["evidence"]))
    parts = [f'<evidence id="{name}" source="{e["source"]}" kind="{"claimed" if e["claimed"] else "measured"}" quality="{e["quality"]}">\n{safe(e["text"][:room])}\n</evidence>'
             for name, e in view["evidence"].items()]
    return (f"{CHAT}\n\nTicket {view['ticket']}: {view['title']}\nThe time in this conversation is {view['as_of']} UTC.\n\n"
            f"The report:\n{json.dumps(view['report'], indent=1)}\n\nThe evidence:\n" + ("\n".join(parts) or "None was saved with this report. You can ask for a tool."))


def safe(text):
    """Public text could contain our own marker, so take it out."""
    return text.replace("<evidence", "<_evidence").replace("</evidence", "</_evidence")


def as_messages(view, said):
    """The saved conversation, in the form that the AI reads."""
    messages = [SystemMessage(background(view))]
    for m in said:
        if m["role"] == "you":
            messages.append(HumanMessage(m["text"]))
        elif m["role"] == "ai":
            messages.append(AIMessage(m["text"]))
        elif m["role"] == "request":
            messages.append(AIMessage(f"May I check this? {m['tool']} {json.dumps(m['arguments'])}. {m['why']}"))
        else:
            messages.append(HumanMessage(f'Yes, you may. The tool answers:\n<evidence id="{m["evidence_id"]}" source="{m["tool"]}">\n{safe(m["text"])}\n</evidence>\nNow answer my question.'))
    return messages


def tool_forms():
    """The tools that the AI may ask for, and the one it answers with."""
    forms = []
    for name in TOOLS_OF_THE_CHAT:
        form = json.loads(json.dumps(TOOLS[name].arguments.model_json_schema()))
        form["properties"] = {"why": {"type": "string", "description": "One sentence for the engineer: what this would show, and why it matters for the question"},
                              **form.get("properties", {})}
        form["required"] = ["why", *form.get("required", [])]
        forms.append({"name": name, "description": f"Ask the engineer for permission to use this. {TOOLS[name].purpose}", "parameters": form})
    return [*forms, {"name": ANSWER, "description": ChatAnswer.__doc__, "parameters": ChatAnswer.model_json_schema()}]


def say(store, model, view, conversation_id, text=None, allow=False, use_tool=None):
    """One turn: the engineer says something, or allows the check that the AI asked for. Returns the new messages."""
    said = store.messages(conversation_id)
    start, last = len(said), said[-1] if said else None
    if len(said) >= MOST_MESSAGES:
        raise ChatError(f"This chat has {MOST_MESSAGES} messages, which is the most. Start a new one")
    if sum(m["cost"] for m in said) >= chat_limit():
        raise ChatError(f"This chat has used its limit of ${chat_limit():.2f}. Start a new one, or raise CHAT_LIMIT")
    waiting = None
    if allow:
        if not last or last["role"] != "request":
            raise ChatError("There is nothing to allow")
        worked, answer = use_tool(last["tool"], {**last["arguments"], "as_of": view["as_of"]})
        found = "\n\n".join(e["summary"] for e in answer) if worked else f"This did not work: {answer}"
        number = 1 + sum(m["role"] == "tool" for m in said)
        store.add_message(conversation_id, "tool", {"tool": last["tool"], "evidence_id": f"C{number}", "text": found[:12000]})  # kept, even if the AI fails now
        said = store.messages(conversation_id)
    elif text and text.strip():
        waiting = {"text": text.strip()[:LONGEST_QUESTION]}
        said = [*said, {"role": "you", **waiting}]
    elif not last or last["role"] != "tool":  # after a tool answer, an empty message means: try to answer again
        raise ChatError("Write a question first")

    reply, cost = model.choose(as_messages(view, said), tool_forms())
    if waiting:  # only now, so that a question is never saved twice when the AI could not be reached
        store.add_message(conversation_id, "you", waiting)
    role, body = read_reply(reply, set(view["evidence"]) | {m["evidence_id"] for m in said if m["role"] == "tool"})
    store.add_message(conversation_id, role, body, cost)
    return store.messages(conversation_id)[start:]


def read_reply(reply, known):
    """What the AI wants to say or to check. An evidence ID that does not exist is taken out."""
    call = reply.tool_calls[0] if reply.tool_calls else None
    if call and call["name"] in TOOLS_OF_THE_CHAT:
        arguments = {k: v for k, v in call["args"].items() if k != "why" and v is not None}
        try:
            TOOLS[call["name"]].arguments.model_validate(arguments)
        except ValidationError:
            return "ai", {"text": "I wanted to check something for this, but could not write the request correctly. Please ask again in other words.", "evidence": []}
        return "request", {"tool": call["name"], "arguments": arguments, "why": str(call["args"].get("why", ""))[:600]}
    given = call["args"] if call else {}
    text = str(given.get("text") or reply.content or "").strip()
    if not text:
        return "ai", {"text": "I did not get a usable answer. Please ask again.", "evidence": []}
    used = [i for i in given.get("evidence", []) if i in known]
    invented = sorted({i for i in re.findall(r"\b[EC]\d+\b", text) if i not in known})
    if invented:
        text += f"\n\n(Our code checked this: {', '.join(invented)} does not exist, so do not rely on that part.)"
    return "ai", {"text": text, "evidence": used}
