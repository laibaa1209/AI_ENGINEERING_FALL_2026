"""
Assignment 03 demo dashboard: the backend.

    docker compose exec app uv run python dashboard/app.py
    then open http://localhost:8765

Every question runs the REAL system, reusing the project's own code:

    part=A  vector search: whole files vs section chunks vs keyword match
    part=B  raw MCP JSON-RPC: initialize, tools/list, tools/call (like steps/02)
    part=C  one-shot LLM + RAG over MCP (like steps/04 and client/main.py)
    part=D  the iterative ReAct agent (client/react_agent.py)
    part=T  the agent's unit tests (pytest)

Each step is streamed to the page as a Server-Sent Event. With &save=name the
same events are written to dashboard/recordings/name.jsonl, so a real run can
be replayed later at a readable speed (that is how the demo video is made).

Stdlib only (http.server). Single user: fine for a local demo.
"""

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ["TQDM_DISABLE"] = "1"

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RECORDINGS = HERE / "recordings"
sys.path.insert(0, str(PROJECT / "assignment"))

import chromadb
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from client import react_agent
from client.main import call_llm, generate_answer, mcp_tools_to_ollama_format
from part_a_retrieval import keyword_search
from part_c_rag_questions import generate_safe_answer
from server.config import CONFIG
from server.indexer import EMBEDDING_FUNCTION

SERVER = StdioServerParameters(
    command="uv", args=["run", "python", "-m", "server.main"], env=dict(os.environ)
)


# =============================================================================
# Part A: vector search, three ways
# =============================================================================

def part_a(q: str, emit) -> None:
    client = chromadb.PersistentClient(path=str(CONFIG["chroma_path"]))
    for collection, method in (("documents", "whole"), ("documents_chunks", "chunks")):
        col = client.get_collection(collection, embedding_function=EMBEDDING_FUNCTION)
        r = col.query(query_texts=["query: " + q], n_results=3)
        emit("search", method=method, count=col.count(), hits=[
            {"id": i, "distance": round(d, 3), "chars": len(doc), "text": doc.removeprefix("passage: ")[:700]}
            for i, d, doc in zip(r["ids"][0], r["distances"][0], r["documents"][0])
        ])
    got = client.get_collection("documents_chunks", embedding_function=EMBEDDING_FUNCTION).get()
    chunks = [{"id": i, "text": t.removeprefix("passage: ")} for i, t in zip(got["ids"], got["documents"])]
    kw = keyword_search(q, chunks)
    emit("keyword", id=kw["id"], matched=kw["matched"])


# =============================================================================
# Part B: MCP spoken as raw JSON-RPC, one line at a time (as in steps/02)
# =============================================================================

def part_b(q: str, emit) -> None:
    emit("status", text="starting the MCP server as a child process: uv run python -m server.main")
    proc = subprocess.Popen(
        ["uv", "run", "python", "-m", "server.main"], cwd=PROJECT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8",
    )

    def send(msg: dict, note: str) -> None:
        emit("wire", dir="send", msg=msg, note=note)
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()

    def recv(note: str) -> None:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("the server exited without answering")
        emit("wire", dir="recv", msg=json.loads(line), note=note)

    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "dashboard-raw-client", "version": "0.1.0"}}},
            "initialize (request, id=1): client states its protocol version and capabilities")
        recv("response with the SAME id=1: server name, its capabilities, agreed version")
        send({"jsonrpc": "2.0", "method": "notifications/initialized"},
             "notification: it has NO id, so the server sends nothing back")
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
             "tools/list (id=2): DISCOVERY - which tools exist?")
        recv("the tool menu: each tool's name, description and inputSchema")
        send({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
              "params": {"name": "search", "arguments": {"query": q, "top_k": 2}}},
             "tools/call (id=3): INVOCATION - run 'search' with these arguments")
        recv("result for id=3: a content array of typed blocks, plus isError")
    finally:
        proc.stdin.close()  # EOF -> the server exits on its own
        proc.wait(timeout=20)
        emit("status", text=f"stdin closed -> server exited with code {proc.returncode}")


# =============================================================================
# Part C: one-shot LLM + RAG (the flow of steps/04_rag.py)
# =============================================================================

async def part_c(q: str, emit, safe: bool) -> None:
    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_tools_to_ollama_format((await session.list_tools()).tools)
            emit("stage", n=1, title="User question", text=q)

            decision = call_llm(q, tools=tools)
            calls = decision.message.tool_calls
            if not calls:
                emit("stage", n=2, title="LLM decision", text="no tool call - answered directly")
                emit("answer", text=(decision.message.content or "").strip())
                return
            name, args = calls[0].function.name, calls[0].function.arguments
            emit("stage", n=2, title="LLM decision", text=f"call {name}({json.dumps(args)})",
                 thinking=(decision.message.thinking or "")[:600])

            emit("wire", dir="send", note="sent for us by the SDK: session.call_tool()",
                 msg={"jsonrpc": "2.0", "method": "tools/call", "params": {"name": name, "arguments": args}})
            result = await session.call_tool(name, args)
            text = result.content[0].text if result.content else ""
            emit("stage", n=3, title="MCP tools/call", text=f"isError={result.is_error}, {len(text)} characters back")
            emit("stage", n=4, title="Retrieved context", text=text)

            answer_fn = generate_safe_answer if safe else generate_answer
            answer = answer_fn(context=text, question=q).strip()
            emit("stage", n=5, title="LLM answer" + (" (safeguarded prompt)" if safe else ""), text=answer)
            emit("answer", text=answer)


# =============================================================================
# Part D: the ReAct agent. Its own printed trace is streamed line by line.
# =============================================================================

class LineWriter:
    """A stdout stand-in: every complete printed line becomes one event."""

    def __init__(self, emit) -> None:
        self.emit, self.buf = emit, ""

    def write(self, s: str) -> int:
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.emit("trace", line=line)
        return len(s)

    def flush(self) -> None:
        pass


async def part_d(q: str, emit) -> None:
    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_tools_to_ollama_format((await session.list_tools()).tools)
            emit("status", text=f"MCP tools offered to the LLM: {[t['function']['name'] for t in tools]}")

            def llm(messages, tools):
                # Same LLM call as the agent's, plus a note of how big the history is.
                chars = sum(len(m["content"] if isinstance(m, dict) else (m.content or "")) for m in messages)
                emit("history", messages=len(messages), chars=chars)
                return react_agent.ask_llm(messages, tools)

            # redirect_stdout is process-wide, so only one agent run at a time
            with contextlib.redirect_stdout(LineWriter(emit)):
                answer = await react_agent.run_agent(q, session, tools, llm=llm)
            emit("answer", text=answer)


# =============================================================================
# Part T: the agent's tests
# =============================================================================

def part_t(emit) -> None:
    proc = subprocess.Popen(
        ["uv", "run", "pytest", "tests/test_react_agent.py", "-v", "--no-header"], cwd=PROJECT,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
    )
    for line in proc.stdout:
        if "::" in line or "passed" in line or "failed" in line:
            emit("test", line=line.rstrip())
    proc.wait()


# =============================================================================
# HTTP
# =============================================================================

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # keep stdout quiet
        pass

    def send_file(self, path: Path, ctype: str) -> None:
        if not path.is_file():
            self.send_error(404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            return self.send_file(HERE / "index.html", "text/html; charset=utf-8")
        if url.path.startswith("/recordings/"):
            name = Path(url.path).name  # no directory parts
            return self.send_file(RECORDINGS / name, "application/x-ndjson")
        if url.path == "/api/run":
            return self.run(parse_qs(url.query))
        self.send_error(404)

    def run(self, params: dict) -> None:
        part = params.get("part", ["A"])[0]
        q = params.get("q", [""])[0].strip()
        safe = params.get("safe", ["0"])[0] == "1"
        save = Path(params.get("save", [""])[0]).name

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        RECORDINGS.mkdir(exist_ok=True)
        record = open(RECORDINGS / f"{save}.jsonl", "w", encoding="utf-8") if save else None
        t0 = time.time()

        def emit(kind: str, **data) -> None:
            event = {"t": round(time.time() - t0, 2), "type": kind, **data}
            line = json.dumps(event, ensure_ascii=False)
            if record:
                record.write(line + "\n")
                record.flush()
            try:
                self.wfile.write(f"data: {line}\n\n".encode("utf-8"))
                self.wfile.flush()
            except OSError:
                pass  # browser went away; keep recording

        emit("meta", part=part, q=q, safe=safe, model=CONFIG["ollama_model"],
             when=time.strftime("%Y-%m-%d %H:%M:%S"))
        try:
            if part == "A":
                part_a(q, emit)
            elif part == "B":
                part_b(q, emit)
            elif part == "C":
                asyncio.run(part_c(q, emit, safe))
            elif part == "D":
                asyncio.run(part_d(q, emit))
            elif part == "T":
                part_t(emit)
        except Exception as error:
            emit("error", text=f"{type(error).__name__}: {error}", detail=traceback.format_exc()[-800:])
        emit("done", seconds=round(time.time() - t0, 1))
        if record:
            record.close()


if __name__ == "__main__":
    print("Dashboard: http://localhost:8765", file=sys.stderr)
    ThreadingHTTPServer(("0.0.0.0", 8765), Handler).serve_forever()
