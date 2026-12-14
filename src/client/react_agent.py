"""
Assignment Part D: an iterative ReAct agent over the MCP tools

    uv run python -m client.react_agent                 # the challenge request
    uv run python -m client.react_agent "your question"

The starter client (client/main.py) is one-shot: the LLM picks one tool once,
and a second call writes the answer. Here the loop is written out by hand:

    while step < MAX_STEPS:
        decision = ask_llm(messages, tools)          # REASON: LLM decides
        if decision has no tool call:
            return decision.content                  # final answer
        result = execute_tool(decision)              # ACT: the app runs it over MCP
        messages += [decision, tool result]          # OBSERVE: fed back to the LLM
    return SAFE_STOP

The LLM never executes anything. It only names a tool and its arguments; this
code checks them and makes the MCP tools/call.
"""

import asyncio
import json
import os
import subprocess
import sys

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from client.main import mcp_tools_to_ollama_format
from server.config import CONFIG

MAX_STEPS = 8

CHALLENGE = (
    "I'm planning to visit the cafe with my cat. Can I sit outside, what food "
    "options are available, and are there any allergy considerations I should know about?"
)

SYSTEM_PROMPT = """You are the assistant for a cafe called The Wandering Kettle.
You know nothing about this cafe except what the tools return.

Work in steps. In each step:
1. Think: list the topics in the user's request - every question they ask, and
   anything about them that matters (for example a pet, a child, an allergy).
   Which topic has no answer in the tool results yet?
2. Act: call ONE tool for that one topic, with a short query.
3. Observe: read the result. If it does not answer the topic, search again
   with different words (for example "animals" or "terrace" instead of
   "sit outside") before giving up on it.
Stop searching once every topic is answered or has been tried twice.

Then write the final answer in two parts:
CONFIRMED: only facts written in the tool results, each with its source file,
  e.g. (faq.txt). Stay close to the wording; add no details they do not state.
NOT FOUND: every topic the tool results do not answer, said plainly.
Never invent cafe policies, menu items, prices or allergy information."""

NUDGE = (
    "You have not checked the cafe documents yet. Use a tool to find the "
    "information before answering."
)

SAFE_STOP = (
    f"I stopped after {MAX_STEPS} steps without reaching a reliable answer. "
    "Please ask a narrower question, or contact the cafe directly."
)


# =============================================================================
# Acting: check the LLM's chosen action, then run it over MCP
# =============================================================================

def validate_call(name: str, args, schemas: dict) -> tuple[dict | None, str | None]:
    """
    Check a tool call against the tool's MCP inputSchema.

    Returns:
        (clean_arguments, None) when the call is valid, or (None, error_text)
        when it is not. The error text goes back to the LLM as the observation,
        so it can correct itself on the next step.
    """
    if name not in schemas:
        return None, f"ERROR: there is no tool called '{name}'. Available tools: {sorted(schemas)}."
    if args is None:
        args = {}
    if isinstance(args, str):  # some models send the arguments as a JSON string
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None, f"ERROR: the arguments for {name} are not valid JSON: {args!r}"
    if not isinstance(args, dict):
        return None, f"ERROR: the arguments for {name} must be a JSON object, got {args!r}"

    props = schemas[name].get("properties", {})
    missing = [k for k in schemas[name].get("required", []) if k not in args]
    if missing:
        return None, f"ERROR: {name} needs the argument(s) {missing}. Schema: {json.dumps(props)}"

    clean = {}
    for key, value in args.items():
        if key not in props:
            continue  # drop arguments the tool does not have
        expected = props[key].get("type")
        if expected == "integer" and not isinstance(value, int):
            try:
                value = int(value)  # "3" -> 3, a common small-model slip
            except (TypeError, ValueError):
                return None, f"ERROR: argument '{key}' of {name} must be an integer, got {value!r}"
        if expected == "string" and not isinstance(value, str):
            return None, f"ERROR: argument '{key}' of {name} must be a string, got {value!r}"
        clean[key] = value
    return clean, None


async def execute_tool(session: ClientSession, name: str, args: dict) -> str:
    """Run one validated tool call over MCP (tools/call) and return its text."""
    try:
        result = await session.call_tool(name, args)
    except Exception as error:  # transport failure, server crash, timeout
        return f"ERROR: the tool {name} could not be run: {error}"
    text = "\n".join(c.text for c in result.content if c.type == "text")
    if result.is_error:
        return f"ERROR: the tool {name} failed: {text}"
    return text or "(the tool returned nothing)"


# =============================================================================
# Reasoning: one LLM call decides the next action
# =============================================================================

def ask_llm(messages: list, tools: list[dict]) -> ollama.Message:
    """Ask the LLM for its next action: a tool call, or the final answer."""
    response = ollama.chat(
        model=CONFIG["ollama_model"],
        messages=messages,
        tools=tools,
        # Thinking stays on (the starter found qwen3 picks tools better with it).
        # The history grows every step, so give it more room than the default.
        options={"num_ctx": 8192},
    )
    return response.message


def short(text: str, n: int = 300) -> str:
    """Squash whitespace and cut, for the trace."""
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + " ..."


# =============================================================================
# The ReAct loop
# =============================================================================

async def run_agent(question: str, session, tools: list[dict], llm=ask_llm,
                    max_steps: int = MAX_STEPS) -> str:
    """
    Reason -> act -> observe, until the LLM answers or max_steps runs out.

    Args:
        question: the user's request
        session: an initialized MCP ClientSession (anything with call_tool)
        tools: tool definitions in Ollama format
        llm: the function that picks the next action (swappable for tests)
        max_steps: hard limit on LLM decisions

    Returns:
        The final answer, or SAFE_STOP when the limit is reached.
    """
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    # The history. It is sent back to the LLM in full on every step.
    messages: list = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    calls_made: set[str] = set()
    deferred: dict[str, str] = {}  # calls the LLM asked for but that have not run yet
    pushbacks = 0  # how many times stopping early was refused (max 2)

    def call_key(name: str, args) -> str:
        """Identify a call by tool + required arguments (top_k=3 vs 5 is the same search)."""
        clean, _ = validate_call(name, args, schemas)
        required = schemas.get(name, {}).get("required", [])
        return f"{name}:{json.dumps({k: (clean or {}).get(k) for k in required}, sort_keys=True)}"

    for step in range(1, max_steps + 1):
        print(f"\n--- Iteration {step} " + "-" * 56)

        # REASON: the LLM looks at the whole history and picks the next action
        decision = llm(messages, tools)
        if getattr(decision, "thinking", None):
            print(f"REASONING  : {short(decision.thinking)}")

        # No tool call means the LLM thinks it has enough: the final answer.
        if not decision.tool_calls:
            if step == 1:
                # Safeguard: an answer before any tool was tried has no evidence
                # behind it. Send it back once.
                print("DECISION   : answered without any evidence -> sent back to use a tool")
                messages += [{"role": "assistant", "content": decision.content or ""},
                             {"role": "user", "content": NUDGE}]
                continue
            pending = [shown for key, shown in deferred.items() if key not in calls_made]
            if pending and pushbacks < 2:
                # Safeguard against stopping early: it asked for these itself.
                print(f"DECISION   : tried to stop with {len(pending)} requested search(es) never run -> sent back")
                messages += [{"role": "assistant", "content": decision.content or ""},
                             {"role": "user", "content":
                              "Before answering, run the searches you asked for that were not run yet: "
                              + "; ".join(pending)}]
                pushbacks += 1
                continue
            print("DECISION   : final answer (enough evidence, stop)")
            return (decision.content or "").strip()

        # One action per iteration. Small models often ask for several tools
        # at once; running only the first means every later choice is made
        # after seeing the previous observation, which is the point of ReAct.
        skipped_note = ""
        if len(decision.tool_calls) > 1:
            skipped = [f"{c.function.name}({json.dumps(c.function.arguments)})"
                       for c in decision.tool_calls[1:]]
            for c, shown in zip(decision.tool_calls[1:], skipped):
                deferred[call_key(c.function.name, c.function.arguments)] = shown
            print(f"NOTE       : {len(decision.tool_calls)} calls requested; running the first, deferring {skipped}")
            decision.tool_calls = decision.tool_calls[:1]
            # Tell the LLM, so it does not believe those topics were searched.
            skipped_note = ("\n\nNOTE: only one tool runs per step. These calls were NOT run "
                            f"and those topics are NOT searched yet: {'; '.join(skipped)}")

        messages.append(decision)  # keep the assistant's tool request in history

        # ACT + OBSERVE
        for call in decision.tool_calls:
            name, raw_args = call.function.name, call.function.arguments
            print(f"ACTION     : {name}({json.dumps(raw_args, ensure_ascii=False)})")

            args, error = validate_call(name, raw_args, schemas)
            key = call_key(name, raw_args)
            if error:
                observation = error
            elif key in calls_made:
                observation = ("NOTE: you already made this exact call; its result is "
                               "above. Search for something else, or give the final answer.")
            else:
                calls_made.add(key)
                observation = await execute_tool(session, name, args)

            hits = [line for line in observation.splitlines() if line.startswith("[")]
            print("OBSERVATION: " + ("\n             ".join(hits) if hits else short(observation, 400)))
            if skipped_note:
                print(f"             {skipped_note.strip()}")
            observation += skipped_note
            messages.append({"role": "tool", "tool_name": name, "content": observation})

    print(f"\nDECISION   : hit MAX_STEPS={max_steps} -> safe stop")
    return SAFE_STOP


async def main() -> None:
    question = " ".join(sys.argv[1:]) or CHALLENGE
    server = StdioServerParameters(
        command="uv", args=["run", "python", "-m", "server.main"], env=dict(os.environ)
    )
    async with stdio_client(server, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_tools_to_ollama_format((await session.list_tools()).tools)
            print(f"LLM: {CONFIG['ollama_model']} | MCP tools: {[t['function']['name'] for t in tools]}")
            print(f"USER: {question}")

            answer = await run_agent(question, session, tools)

    print("\n" + "=" * 72 + "\nFINAL ANSWER\n" + "=" * 72)
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())
