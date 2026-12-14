"""
Assignment Part C: LLM + RAG over MCP, several questions in one session

    uv run python assignment/part_c_rag_questions.py

Uses the starter's own client functions (src/client/main.py) and prints each
stage of the flow for every question:

    user question -> LLM tool decision -> MCP tools/call -> retrieved context -> LLM answer

The last question is NOT answered anywhere in the cafe documents. It is asked
twice: once with the starter's prompt, once with a safeguarded prompt that
tells the model exactly what to say when the context lacks the answer.
"""

import asyncio
import os
import subprocess

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from client.main import call_llm, generate_answer, mcp_tools_to_ollama_format
from server.config import CONFIG

SERVER = StdioServerParameters(
    command="uv", args=["run", "python", "-m", "server.main"], env=dict(os.environ)
)

QUESTIONS = [
    "What time do you close on Saturday?",                        # opening hours
    "How much does a cafe latte cost?",                           # drinks / prices
    "I have a severe nut allergy. Is the almond croissant safe?", # allergies
    "How do I get to the cafe from the station?",                 # directions / access
    "Can I book a table for a group of six people?",              # FAQ / reservations
    "Where are staff supposed to take their breaks?",             # staff policy
]
NOT_IN_DOCS = "Do you host live music nights, and how much are the tickets?"

NOT_FOUND = "I'm sorry, the cafe's documents do not contain that information."

# Prompt-level safeguard: name the failure case and give the exact fallback.
SAFE_PROMPT = """Answer the question using only the reference material below.
If the reference material does not contain the answer, reply exactly:
"{not_found}"
Do not guess and do not use outside knowledge.

[Reference]
{context}

[Question]
{question}

[Answer]"""


def generate_safe_answer(context: str, question: str) -> str:
    """Same call as client.main.generate_answer, with the safeguarded prompt."""
    prompt = SAFE_PROMPT.format(not_found=NOT_FOUND, context=context, question=question)
    response = ollama.chat(
        model=CONFIG["ollama_model"],
        messages=[{"role": "user", "content": prompt}],
        think=False,
    )
    return response.message.content


async def ask(session: ClientSession, tools: list[dict], question: str, answer_fn) -> None:
    """One question through the full flow, printing every stage."""
    print("\n" + "=" * 78)
    print(f"[1] USER QUESTION : {question}")

    decision = call_llm(question, tools=tools)
    calls = decision.message.tool_calls
    if not calls:
        print("[2] LLM DECISION  : answer directly, no tool")
        print(f"[5] ANSWER        : {decision.message.content.strip()}")
        return
    name, args = calls[0].function.name, calls[0].function.arguments
    print(f"[2] LLM DECISION  : call tool {name}({args})")

    result = await session.call_tool(name, args)
    context = result.content[0].text if result.content else ""
    print(f"[3] MCP tools/call: {name} -> is_error={result.is_error}, {len(context)} chars back")

    hits = [line for line in context.splitlines() if line.startswith("[")]
    print("[4] RETRIEVED     :")
    for line in hits or [context[:200]]:
        print(f"      {line}")

    answer = answer_fn(context=context, question=question)
    print(f"[5] LLM ANSWER    : {answer.strip()}")


async def main() -> None:
    print(f"LLM: {CONFIG['ollama_model']}")
    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_tools_to_ollama_format((await session.list_tools()).tools)

            for question in QUESTIONS:
                await ask(session, tools, question, generate_answer)

            print("\n" + "#" * 78)
            print("# Question not covered by the documents - starter prompt")
            print("#" * 78)
            await ask(session, tools, NOT_IN_DOCS, generate_answer)

            print("\n" + "#" * 78)
            print("# Same question - safeguarded prompt")
            print("#" * 78)
            await ask(session, tools, NOT_IN_DOCS, generate_safe_answer)


if __name__ == "__main__":
    asyncio.run(main())
