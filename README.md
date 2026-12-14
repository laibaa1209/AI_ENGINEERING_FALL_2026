# The Wandering Kettle — Knowledge Assistant Bot

**AI Engineering · Assignment 03 · MCP • RAG • ReAct Agents**
Laiba Bint-e-Zia (23k-0006)

A question-answering assistant for the fictional café *The Wandering Kettle*. It searches the café's documents with vector search (ChromaDB), exposes that search as an MCP tool, answers questions with a local LLM, and extends this into an iterative ReAct agent.

Built on the starter project [mcp-rag-from-scratch](https://github.com/t-ishii66/mcp-rag-from-scratch).

## What is in this repository

| Part | Files | What |
|------|-------|------|
| A | `src/server/indexer.py`, `src/server/main.py` | Indexing and search. **Improvement:** each document is split into sections (one per heading) with `source` and `section` metadata; the MCP `search` tool uses these sections. |
| A | `assignment/part_a_retrieval.py` | 8 test questions: whole-file vs section retrieval, plus semantic vs keyword examples |
| B | `steps/02_mcp_raw.py`, `steps/03_mcp_sdk.py` | MCP as raw JSON-RPC, and with the official SDK |
| C | `steps/04_rag.py`, `assignment/part_c_rag_questions.py` | LLM + RAG: 6 café questions, a question not in the documents, and a safeguarded prompt |
| D | `src/client/react_agent.py` | Iterative ReAct agent: hand-written loop, history, `MAX_STEPS`, tool validation and error handling |
| D | `tests/test_react_agent.py` | Tests for the agent loop and the section splitter |
| Demo | `dashboard/` | Web dashboard showing each part (search results, MCP messages, RAG stages, agent iterations) |
| — | `data/documents/` | The 7 café documents |
| — | `evidence/` | Saved output of every run |
| — | `report/` | Report (Word and PDF) |
| — | `demo/` | Demo video |

## Tech stack

Python · ChromaDB · `intfloat/multilingual-e5-small` embeddings · MCP Python SDK · Ollama with `qwen3:1.7b` · Docker · uv

## Setup

Requires Docker Desktop and Ollama.

```bash
docker compose up -d --build

# Ollama: either inside the container ...
docker compose exec ollama ollama pull qwen3:1.7b
# ... or on the host (the model is downloaded once, on the host)
cp .env.example .env        # OLLAMA_HOST=http://host.docker.internal:11434
ollama pull qwen3:1.7b
docker compose up -d

# Build the search index
docker compose exec app uv run python -m server.indexer
```

## Running each part

```bash
# Part A: vector search
docker compose exec app uv run python steps/01_chromadb.py
docker compose exec app uv run python assignment/part_a_retrieval.py

# Part B: MCP
docker compose exec app uv run python steps/02_mcp_raw.py
docker compose exec app uv run python steps/03_mcp_sdk.py

# Part C: LLM + RAG
docker compose exec app uv run python steps/04_rag.py
docker compose exec app uv run python assignment/part_c_rag_questions.py

# Part D: ReAct agent
docker compose exec app uv run python -m client.react_agent
docker compose exec app uv run python -m client.react_agent "What time do you close on Friday?"

# Tests
docker compose exec app uv run pytest
```

The LLM runs on the CPU, so Parts C and D take a few minutes per question.

## Dashboard

```bash
docker compose exec -d app uv run python dashboard/app.py
```

Open http://localhost:8765, choose a part (A–D), and ask a question.
