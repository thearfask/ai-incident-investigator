"""Tracing with Langfuse: what the agent did, step by step, with tokens and cost.

It is off until LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are in .env, and the agent works
the same either way. One run is one trace. All runs of one ticket are one session, so
re-checks sit next to the first investigation. The rest of the project never sees Langfuse.
"""
import json
import os
import re
from contextlib import contextmanager

# Evaluators and dashboards in Langfuse find steps by these names, so keep them stable.
RUN_NAME = "investigate-incident"
AI_NAMES = {"investigate": "decide-next-question", "write": "write-report", "check": "review-report"}

SECRETS = ("PHABRICATOR_TOKEN", "OPENAI_API_KEY", "SERVER_TOKEN", "DATABASE_URL", "LANGFUSE_SECRET_KEY", "CONTACT_EMAIL")
EMAIL = re.compile(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")

AI_KEY = re.compile(r"(?<![A-Za-z0-9])sk-[\w*-]{16,}")  # also a key that was typed in for one run, and the half-hidden one in an error of OpenAI


def enabled():
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def hide(text):
    """Takes our keys and any email address out of a text."""
    for name in SECRETS:
        secret = os.environ.get(name)
        if secret and len(secret) >= 6:  # a very short value would blank out ordinary words
            # Traces hold JSON, where some characters of a key may be written differently.
            text = text.replace(secret, f"[{name}]").replace(json.dumps(secret)[1:-1], f"[{name}]")
    return EMAIL.sub("[email]", AI_KEY.sub("[AI key]", text))


def _mask(*, params):
    """Langfuse calls this with everything it is about to send."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch
    patches = {}
    for identifier, span in params.spans.items():
        changed = {k: hide(v) for k, v in span.attributes.items() if isinstance(v, str) and hide(v) != v}
        if changed:
            patches[identifier] = OtelSpanPatch(set_attributes=changed)
    return MaskOtelSpansResult(span_patches=patches)


def start(**options):
    """Connects to Langfuse. Call it once, after .env is loaded."""
    if enabled():
        from langfuse import Langfuse
        Langfuse(mask_otel_spans=_mask, **options)


def check():
    """Asks Langfuse whether our keys work. Returns a sentence to show."""
    if not enabled():
        return "Langfuse is off: LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY is missing in .env."
    from langfuse import get_client
    try:
        return "Langfuse accepted the keys." if get_client().auth_check() else "Langfuse did not accept the keys."
    except Exception as error:
        return f"Langfuse could not be reached or refused the keys: {type(error).__name__}: {hide(str(error))[:200]}"


def stop():
    """Sends what is still waiting. Without this, a short program ends before its trace is sent."""
    if enabled():
        from langfuse import get_client
        get_client().shutdown()


def flush():
    """Sends what is waiting and stays connected, for a program that keeps running."""
    if enabled():
        from langfuse import get_client
        get_client().flush()


def callbacks():
    """Lets LangGraph report every step and every AI call, with model, tokens and cost."""
    if not enabled():
        return []
    from langfuse.langchain import CallbackHandler

    class Handler(CallbackHandler):
        def on_chain_start(self, serialized, inputs, **rest):
            # LangChain reads each answer in about nine small steps, all called Runnable-something.
            # Leave them out. What happens inside them then shows up directly under our own step.
            if not (rest.get("name") or "").startswith("Runnable"):
                return super().on_chain_start(serialized, inputs, **rest)

        def on_chat_model_start(self, serialized, messages, *, metadata=None, **rest):
            # Name the call after its purpose. The default is the class name, such as ChatOpenAI.
            step = (metadata or {}).get("langgraph_node")
            if step in AI_NAMES:
                rest["name"] = AI_NAMES[step]
            return super().on_chat_model_start(serialized, messages, metadata=metadata, **rest)

    return [Handler()]


class _Off:
    """Stands in for a Langfuse observation when tracing is off."""

    def update(self, **_):
        pass


@contextmanager
def run(ticket, version, as_of, **details):
    """One investigation: the top of the trace."""
    if not enabled():
        yield _Off()
        return
    from langfuse import get_client, propagate_attributes
    metadata = {"ticket": ticket, "version": version, **details}
    with propagate_attributes(trace_name=RUN_NAME, session_id=ticket, metadata=metadata):
        with get_client().start_as_current_observation(
                name=RUN_NAME, as_type="agent", input={"ticket": ticket, "time_limit": as_of.isoformat()}) as top:
            try:
                yield top
            except Exception as error:
                top.update(level="ERROR", status_message=f"{type(error).__name__}: {str(error)[:500]}")
                raise


def tool(name, arguments, call):
    """Runs call() as one tool step. LangChain cannot see our tools, because the gateway runs them."""
    if not enabled():
        return call()
    from langfuse import get_client
    with get_client().start_as_current_observation(name=name, as_type="tool", input=arguments) as step:
        answer = call()
        step.update(output=answer["evidence"] or answer["message"], metadata={"status": answer["status"]})
        if answer["status"] != "ok":
            step.update(level="ERROR" if answer["status"] == "failed" else "WARNING", status_message=answer["message"])
        return answer
