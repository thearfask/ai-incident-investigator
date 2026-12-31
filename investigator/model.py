"""The AI model. To change it, change AI_MODEL in .env, for example:

  AI_MODEL=openai:gpt-6-luna      the investigator
  AI_CHECKER=openai:gpt-6-luna    reviews the draft
  AI_TIER=flex                    slower and half price. Use "default" for models without it

Another company's model also needs its package, such as langchain-anthropic, and its key.
The rest of the project only uses ask() and choose(), so nothing else changes.
"""
import json
from datetime import timedelta

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

CHEAPEST = "openai:gpt-6-luna"
# US dollars per million tokens: input, cached input, output. From OpenAI, 29 December 2026.
PRICES = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-6.3-astra": (8.00, 0.40, 40.00),
}
# A model that is not listed is counted at a high price, so the spending limit still protects you.
UNKNOWN_PRICE = (10.00, 10.00, 50.00)
CACHE_WRITE = 1.25  # OpenAI charges a quarter more for input that it stores for reuse
LONGEST_ANSWER = 8000  # tokens, thinking included, so that one call can never cost much


class ModelError(RuntimeError):
    pass


class Model:
    def __init__(self, name=CHEAPEST, tier="flex", **options):
        self.name, openai = name, name.startswith("openai:")
        cheap = openai and tier == "flex"
        if openai:
            options.setdefault("use_responses_api", True)
        if cheap:
            options["service_tier"] = "flex"
        # Flex can be slow or busy, so wait longer and try more often. A busy reply costs nothing.
        self.chat = init_chat_model(name, max_retries=6, timeout=900, max_tokens=LONGEST_ANSWER, **options)
        self.last_usage = {}  # tokens of the latest call, for whoever wants to show them
        self.cheap, self.price = cheap, PRICES.get(name.split(":")[-1], UNKNOWN_PRICE)

    def ask(self, rules, question, shape):
        """Sends one question and returns (an answer in the given shape, what it cost)."""
        reply = self.chat.with_structured_output(shape, include_raw=True).invoke(
            [("system", rules), ("human", question)])
        cost = self._price_of(reply["raw"])
        if reply["parsed"] is None:
            raise ModelError(f"{self.name} did not answer in the expected form: {reply['parsing_error']}")
        return reply["parsed"], cost

    def choose(self, messages, tools, only=None):
        """The next turn of a conversation. The AI must answer with one tool call, or with the tool named in `only`.
        Returns (its message, what it cost)."""
        functions = [{"type": "function", "function": tool} for tool in tools]
        options = {"parallel_tool_calls": False} if self.name.startswith("openai:") else {}
        reply = self.chat.bind_tools(functions, tool_choice=only or "any", **options).invoke(messages)
        return reply, self._price_of(reply)

    def _price_of(self, reply):
        self.last_usage = count_tokens(getattr(reply, "usage_metadata", None) or {})
        # OpenAI says which tier it really used. If it was not flex, count the full price.
        used = (getattr(reply, "response_metadata", None) or {}).get("service_tier") or "flex"
        return self._cost(self.last_usage) * (0.5 if self.cheap and used == "flex" else 1)

    def _cost(self, tokens):
        fresh = tokens["in"] - tokens["reused"] - tokens["stored"]
        full, reduced, output = self.price
        return ((fresh + tokens["stored"] * CACHE_WRITE) * full + tokens["reused"] * reduced + tokens["out"] * output) / 1_000_000


def count_tokens(usage):
    """The tokens of one call, with plain names. On the flex tier LangChain puts flex_ before some of its names."""
    def detail(group, name):
        found = usage.get(group) or {}
        return found.get(name) or found.get(f"flex_{name}") or 0
    return {"in": usage.get("input_tokens", 0), "reused": detail("input_token_details", "cache_read"),
            "stored": detail("input_token_details", "cache_creation"), "out": usage.get("output_tokens", 0),
            "thinking": detail("output_token_details", "reasoning")}


class _Script(BaseChatModel):
    """Looks like an AI model to LangGraph and Langfuse, but only repeats what it is given."""
    line: str = ""
    call: dict = {}

    @property
    def _llm_type(self):
        return "rehearsal"

    @property
    def _identifying_params(self):
        return {"model_name": "rehearsal-no-ai"}

    def _generate(self, messages, stop=None, run_manager=None, **_):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.line, tool_calls=[self.call] if self.call else []))])


class Rehearsal:
    """Plays a fixed script instead of thinking. It has no key and no internet, so it is always free.
    It uses every tool once on the real systems, and shows how our code sends back a conclusion that comes too early."""
    name = "rehearsal (no AI)"

    def __init__(self, as_of, service="eventstreams", change=1289978, upgrade=1289357, live="2026-05-27 16:12"):
        week = {"start": f"{as_of - timedelta(days=14):%Y-%m-%d}", "end": f"{as_of:%Y-%m-%d}"}
        named = {"label": "namespace", "value": service}
        self.calls = [
            ("conclude", {}),  # too early, so it is sent back
            ("find_service", {"name": service}),
            ("read_metric", {"measurement": "container_memory_working_set_bytes", "days": 2, **named}),
            ("explain_deployment", {"service": service, "when": live}),
            ("search_alarms", {"words": [service], **week}),
            ("search_deployments", {"words": [service], **week}),
            ("search_changes", {"project": "operations/deployment-charts", "words": [service], **week}),
            ("read_change", {"number": change}),
            ("read_change", {"number": upgrade, "word": "timeout"})]

    def choose(self, messages, tools, only=None):
        name, arguments = self.calls.pop(0) if self.calls and not only else ("conclude", {})
        if name == "conclude":
            answer = {"answer": "Rehearsal", "evidence": [], "could_not_check": "Rehearsal: no AI looked at this"}
            arguments = {**{q: answer for q in ("health", "start", "changes", "mechanism", "alternatives")},
                         "kind": "incident", "kind_reason": "Rehearsal",
                         "theories": [{"theory": "Rehearsal", "status": "ruled out", "evidence_for": [], "evidence_against": []}]}
        else:
            arguments = {"learned": "Rehearsal: this step comes from a script", "useful": "unclear", "theory": "Rehearsal", "expect": "Rehearsal",
                         **arguments}
        call = {"name": name, "args": arguments, "id": f"call_{len(messages)}", "type": "tool_call"}
        return _Script(call=call).invoke(messages), 0.0

    def ask(self, rules, question, shape):
        answer = {
            "Report": {"summary": "", "findings": [{"about": "other", "fact": "This was a rehearsal", "evidence": ["E1"]}], "causes": [{"cause": "None: this is only a rehearsal", "confidence": "low",
                                                  "explanation": "No AI looked at the evidence", "evidence": ["E1"]}],
                       "timeline": [], "could_not_check": [], "next_steps": [], "changed_since_last": ""},
            "Review": {"verdicts": [{"cause_number": 1, "verdict": "supported", "reason": "Rehearsal"}], "wrong_moments": [], "wrong_findings": [],
                       "summary": "Rehearsal finished: the map, the tools, the steps and the tracing work. No AI was used."},
        }[shape.__name__]
        reply = _Script(line=json.dumps(answer)).invoke([("system", rules), ("human", question)])
        return shape.model_validate_json(reply.content), 0.0
