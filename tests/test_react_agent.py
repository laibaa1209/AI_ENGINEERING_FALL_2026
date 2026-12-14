"""
Tests for the Part D ReAct loop and the Part A section chunker.

The LLM is replaced by a script of decisions, and the MCP session by a fake,
so these run without Ollama and show exactly how the loop reacts.
"""

from ollama import Message

from client.react_agent import SAFE_STOP, run_agent, validate_call
from server.indexer import split_into_sections

TOOLS = [
    {"type": "function", "function": {"name": "search", "description": "", "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
        "required": ["query"]}}},
]
SCHEMAS = {"search": TOOLS[0]["function"]["parameters"]}


def tool_call(name, args):
    return Message(role="assistant", content="", tool_calls=[
        Message.ToolCall(function=Message.ToolCall.Function(name=name, arguments=args))])


def answer(text):
    return Message(role="assistant", content=text)


class FakeSession:
    def __init__(self):
        self.calls = []

    async def call_tool(self, name, args):
        self.calls.append((name, args))

        class Text:
            type, text = "text", f"result for {args}"

        class Result:
            content, is_error = [Text()], False
        return Result()


def scripted(*decisions):
    """An 'LLM' that returns the given decisions in order, recording what it saw."""
    seen = []

    def llm(messages, tools):
        seen.append(list(messages))
        return decisions[len(seen) - 1]
    llm.seen = seen
    return llm


async def test_multiple_tool_calls_then_answer():
    llm = scripted(tool_call("search", {"query": "terrace animals"}),
                   tool_call("search", {"query": "food menu"}),
                   answer("CONFIRMED: ..."))
    session = FakeSession()
    out = await run_agent("q", session, TOOLS, llm=llm)

    assert out == "CONFIRMED: ..."
    assert [a["query"] for _, a in session.calls] == ["terrace animals", "food menu"]
    # Each step sees the previous observations in its history.
    assert llm.seen[2][-1]["role"] == "tool"
    assert "food menu" in llm.seen[2][-1]["content"]


async def test_invalid_tool_name_is_reported_not_executed():
    llm = scripted(tool_call("delete_everything", {}), answer("done"))
    session = FakeSession()
    await run_agent("q", session, TOOLS, llm=llm)

    assert session.calls == []
    assert "no tool called 'delete_everything'" in llm.seen[1][-1]["content"]


async def test_max_steps_gives_safe_stop():
    llm = scripted(*[tool_call("search", {"query": f"q{i}"}) for i in range(3)])
    out = await run_agent("q", FakeSession(), TOOLS, llm=llm, max_steps=3)
    assert out == SAFE_STOP


async def test_repeated_call_is_not_run_twice():
    same = tool_call("search", {"query": "dogs"})
    session = FakeSession()
    await run_agent("q", session, TOOLS, llm=scripted(same, same, answer("ok")))
    assert len(session.calls) == 1


async def test_answer_without_evidence_is_sent_back_once():
    llm = scripted(answer("made up"), tool_call("search", {"query": "x"}), answer("grounded"))
    assert await run_agent("q", FakeSession(), TOOLS, llm=llm) == "grounded"


async def test_only_one_action_per_iteration():
    both = tool_call("search", {"query": "a"})
    both.tool_calls.append(tool_call("search", {"query": "b"}).tool_calls[0])
    session = FakeSession()
    # stopping with "b" never run is refused twice, so three "ok"s
    await run_agent("q", session, TOOLS, llm=scripted(both, answer("ok"), answer("ok"), answer("ok")))
    assert session.calls == [("search", {"query": "a"})]


async def test_stopping_with_deferred_calls_is_sent_back():
    both = tool_call("search", {"query": "a"})
    both.tool_calls.append(tool_call("search", {"query": "b"}).tool_calls[0])
    llm = scripted(both, answer("early"), tool_call("search", {"query": "b", "top_k": 2}), answer("full"))
    session = FakeSession()
    assert await run_agent("q", session, TOOLS, llm=llm) == "full"
    assert [a["query"] for _, a in session.calls] == ["a", "b"]


def test_validate_call_handles_malformed_arguments():
    assert validate_call("search", {"query": "a", "top_k": "3"}, SCHEMAS) == ({"query": "a", "top_k": 3}, None)
    assert validate_call("search", '{"query": "a"}', SCHEMAS) == ({"query": "a"}, None)
    assert "needs the argument" in validate_call("search", {}, SCHEMAS)[1]
    assert "not valid JSON" in validate_call("search", "{oops", SCHEMAS)[1]
    assert "must be an integer" in validate_call("search", {"query": "a", "top_k": "many"}, SCHEMAS)[1]


def test_split_into_sections():
    text = "The Cafe - FAQ\n\nANIMALS\n\nDogs on the terrace.\n\nPAYMENT\n\nCash only.\n"
    chunks = split_into_sections("faq.txt", text)
    assert [c["id"] for c in chunks] == ["faq.txt#ANIMALS", "faq.txt#PAYMENT"]
    assert chunks[0]["text"] == "The Cafe - FAQ\nANIMALS\nDogs on the terrace."
