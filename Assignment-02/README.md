<div align="center">

# 🧊 Rubik's Cube Race

### Fast decision models vs. frontier LLMs: one scrambled cube, one move at a time

**Laiba Bint-e-Zia** &nbsp;·&nbsp; **Roll No. 23K-0006**

[▶ Ollama Cloud demo](https://www.loom.com/share/05f5e9fd3e5f41bb93f7e1daf89b311c) &nbsp;|&nbsp; [▶ OpenRouter demo](https://www.loom.com/share/51095e49cdc34425a637beb42512df8e)

</div>

---

> **The short version.** Every model sees the same 3×3 cube, scrambled exactly 3 moves away from
> solved, and has to answer with a single move each turn. The race measures two things: **speed**
> (how long each decision takes) and **quality** (solve rate, move count, optimality gap and sticker
> progress). Every paid request is counted against a hard budget that the backend enforces.

## 📸 Screenshots

**A race in progress.** Four models play the same scramble, and each layer turn is animated live.

![A mock race in progress, with cube layers mid-turn](docs/screenshots/race-live.png)

<table>
<tr>
<td width="50%"><b>Race finished.</b> Medals go to the solvers, ranked by time. The others are marked unsolved.</td>
<td width="50%"><b>Stats dashboard.</b> The recorded Ollama Cloud and OpenRouter results, with the five answers.</td>
</tr>
<tr>
<td><img src="docs/screenshots/race-finished.png" alt="Finished mock race with medals"></td>
<td><img src="docs/screenshots/stats.png" alt="Stats dashboard built from the recorded results"></td>
</tr>
</table>

<sub>The race screenshots come from MOCK mode, which uses offline players and makes no API calls. The stats screenshot comes from the files in <code>sample_results/</code>.</sub>

## 📑 Table of contents

- [Key findings](#-key-findings)
- [Quick start](#-quick-start)
- [How the race works](#-how-the-race-works)
- [Contestants](#-contestants)
- [Detailed results](#-detailed-results)
- [System design](#-system-design)
- [Protecting the paid API](#-protecting-the-paid-api)
- [Configuration](#-configuration)
- [Repository layout](#-repository-layout)
- [Tests](#-tests)

---

## 🏁 Key findings

All experiments used **seed 1**. Answers to the five assignment questions:

| # | Question | Finding |
|:-:|---|---|
| **1** | Which model decides fastest? | **`typesafe/jev-1.13`** among the OpenRouter models (1.71 s per move). Across both experiments the fastest was `gemma4:31b` on Ollama Cloud (0.88 s). |
| **2** | Which model solves most often? | No model solved this seed within its limit, so every solve rate is 0 %. |
| **3** | Who found the shortest solution, and how close was it to optimal? | The optimum is 3 moves. Because no run finished, no gap can be reported. **Claude** came closest, with 39 of 54 stickers in place. |
| **4** | Was the fastest model also the best? | No. The fastest decision model made no net progress, and the slowest model, Claude, made the most. |
| **5** | What do we recommend? | A **hybrid** setup. A fast decision model proposes each move (about 1.7 s and well under $0.0001 per call), and a frontier LLM checks the move or takes over when the proposal does not improve the cube. This is an early indication from a single seed. |

The **Stats dashboard** (`/stats.html`) builds the same table live from the recorded data.

---

## 🚀 Quick start

You need **Python 3.11+** and an internet connection, because the UI loads Three.js, Chart.js
and a web font from CDNs. There is no build step and no `npm install`.

```bash
python -m venv venv
venv\Scripts\activate                 # Windows
# source venv/bin/activate            # macOS / Linux

pip install -r requirements.txt
copy .env.example .env                # cp on macOS / Linux, then fill in your keys

python -m uvicorn server:app --port 8000
```

Then open **http://localhost:8000**. Adding `?demo=1` to the address starts a MOCK rehearsal
automatically.

| Mode | Purpose | Requirements |
|---|---|---|
| 🧪 **MOCK** | Offline players with no network access, for development and rehearsals | none |
| 🦙 **OLLAMA** | Races the four Ollama Cloud models, one after another by default | `OLLAMA_API_KEY` |
| 💳 **OPENROUTER** | The paid experiment: three decision models plus Claude, all behind the budget guard | `OPENROUTER_API_KEY` and `LIVE_OPENROUTER=true` |

Choose a mode and a seed (a given seed always produces the same puzzle), then click
**▶ START RACE**. **↺ RESET** puts the cubes back to the scrambled state. When a race is over,
open the **Stats dashboard** and filter the results by mode.

Two helper scripts:

```bash
python scripts/mock_dry_run.py               # run the adapters offline
python scripts/ollama_smoke.py gpt-oss:20b   # make one call to check the Ollama Cloud connection
```

---

## ⚙️ How the race works

### The decision loop

The task is framed the same way as a Snake-game agent: each turn takes one state and returns one
action.

```
54-letter facelet state + last 5 moves ──► model ──► one of 18 moves
                 ▲                                          │
                 └────────── engine applies the move ◄──────┘
```

A model keeps playing until the cube is solved or it reaches its move limit. Every loop in the
code has a fixed upper bound, so a model can never keep sending requests without limit.

### The cube engine (`engine/cube.py`)

- **State:** a 54-character string in `URFDLB` order, following the standard Kociemba layout.
  Each face is read left to right and top to bottom, as seen from outside the cube.
- **Moves:** the 18 moves `U U' U2 R R' R2 F F' F2 D D' D2 L L' L2 B B' B2`, scored in the
  **half-turn metric**, where every move costs 1.
- **How it is built:** each sticker is tracked by its position in space. A face turn rotates one
  layer by 90°, which gives a precomputed permutation of the facelets. The engine is checked
  against independent reference strings and against group identities, such as a move followed by
  its inverse, four quarter turns in a row, and `(R U R' U')⁶`.

### A start state that is exactly 3 moves from solved (`engine/optimal.py`)

- A breadth-first search outward from the solved cube finds **1 / 18 / 243 / 3,240** states at
  depths 0 to 3. These match the published half-turn-metric counts.
- A seeded random scramble is generated, with no two consecutive moves on the same face so that
  nothing cancels out. The scramble is kept only if the BFS table confirms its true distance is
  **exactly 3**. The same seed always gives the same puzzle.
- The BFS table also stores an optimal solution. That defines the **optimality gap**
  (`moves used − 3`) for every run that solves the cube.

### Fair-play rules

| Rule | How it is enforced |
|---|---|
| Identical start | Each race uses one scramble, and every contestant gets it. A test checks this. |
| Identical prompt | Every model gets the same prompt: the rules, the 54-letter state, the last 5 moves and the definitions of the 18 moves. |
| Strict validation | The reply has to be one of the 18 move strings exactly. An invalid reply wastes the turn and is never corrected silently. |
| Equal timeout | Each request has 60 s, for every model. |
| Move cap | Each model gets at most 20 moves. A model that has not solved the cube by then is marked **UNSOLVED**. |
| Claude cap | Claude gets at most **5** real requests across the whole experiment, with **no retries**. |

### What is measured

Every run records:

- whether the cube was solved, and the number of moves used
- **live** latency for each move, kept separate from the time taken to serve a cached response
- the optimality gap
- API calls, cache hits and invalid outputs
- actual cost in USD, read from the API's `usage.cost` field
- **sticker progress**, the number of stickers in their solved position (between 6 and 54). This
  lets us compare runs that did not finish.

---

## 🤖 Contestants

### OpenRouter (the main experiment)

| Model | Kind | Endpoint |
|---|---|---|
| `typesafe/jev-1.13` | Decision model | `POST /api/alpha/decisions`, a typed `choice` question with the 18 moves as its criteria |
| `openai/gpt-6-luna-decisions` | Decision model | same as above |
| `cloudflare/clef` | Decision model | same as above |
| `anthropic/claude-opus-5.5` | Frontier LLM | `POST /api/v1/chat/completions`, JSON-schema output, low reasoning effort |

### Ollama Cloud (test runs)

These are the Ollama Cloud models we had access to. Each is called through Ollama's chat API, and
its reply is constrained by a JSON schema. Before the race, each model gets one warm-up call that
is not counted, so model loading time does not affect the measurements. Models race one after
another so that their latencies do not interfere.

| Model | Role | Reasoning |
|---|---|---|
| `gpt-oss:20b` | Small, fast model that stands in for the System-1 decision model | low |
| `gpt-oss:120b` | Frontier-style LLM | low |
| `gemma4:31b` | Frontier-style LLM | default |
| `nemotron-3-super` | Frontier-style LLM | off |

---

## 📊 Detailed results

All runs used the same puzzle:

| Field | Value |
|---|---|
| Seed | 1 |
| Scramble | `R2 U' R'` |
| Start state | `DDFUUFUURBRRFRRFRRLLDFFUFFUDDLDDBDDBFBBLLLLLLURRUBBUBB` |
| Optimal solution length | **3 moves** |
| Stickers in place at the start | **30 / 54** |

Raw data: [`sample_results/openrouter_seed1.json`](sample_results/openrouter_seed1.json) ·
[`sample_results/ollama_seed1.json`](sample_results/ollama_seed1.json)

### OpenRouter

| Model | Moves | Outcome | Stickers (start → end, best) | Calls | Avg live latency | Cost |
|---|:-:|---|:-:|:-:|:-:|:-:|
| `typesafe/jev-1.13` | 20 / 20 | Unsolved (move cap) | 30 → 30 (34) | 20 | **1.71 s** | $0.00093 |
| `openai/gpt-6-luna-decisions` | 20 / 20 | Unsolved (move cap) | 30 → 28 (34) | 20 | 1.79 s | $0.00144 |
| `cloudflare/clef` | 20 / 20 | Unsolved (move cap) | 30 → 26 (30) | 20 | 1.81 s | $0.00101 |
| `anthropic/claude-opus-5.5` | 4 | **Stopped at the 5-request Claude cap** | **30 → 39 (39)** | 5 | 14.1 s | $0.0721 |

<sub>"Calls" includes every request sent, even one that did not return a move.</sub>

- 🛡️ **The budget guard worked as intended.** The backend stopped Claude as soon as it had used
  its 5 requests (status `BUDGET EXHAUSTED`). The whole experiment ended at exactly **65 / 65**
  requests, for a total real cost of about **$0.075**.
- ⚡ The decision models took **about 1.7–1.8 s** per move, roughly **8× faster** than Claude's
  14 s. They also cost about **$0.00005–0.00007 per call**, against about **$0.014** per call for
  Claude.
- 🧠 Claude made the most progress in the moves it was allowed, gaining **9 stickers** (30 → 39).
- Because no run reached the solved state, the optimality gap (`moves − 3`) does not apply.

### Ollama Cloud

| Model | Moves | Outcome | Stickers (start → end, best) | Avg latency / move | Total time |
|---|:-:|---|:-:|:-:|:-:|
| `gpt-oss:20b` | 20 / 20 | Unsolved (move cap) | 30 → 22 (34) | 1.03 s | 20.7 s |
| `gpt-oss:120b` | 20 / 20 | Unsolved (move cap) | 30 → 26 (34) | 1.08 s | 21.5 s |
| `gemma4:31b` | 20 / 20 | Unsolved (move cap) | 30 → 19 (30) | **0.88 s** | **17.8 s** |
| `nemotron-3-super` | 20 / 20 | Unsolved (move cap) | 30 → 14 (39) | 1.59 s | 31.8 s |

- The whole pipeline worked for all four models: the warm-up ran, every reply was a valid JSON
  move (no invalid outputs), the 20-move cap was enforced and the results were saved.
- `gemma4:31b` made the fastest decisions. `nemotron-3-super` reached 39 / 54 stickers at its best
  point, the closest any Ollama model came to solving the cube.

---

## 🏗️ System design

```mermaid
flowchart LR
  UI["Browser UI<br/>Three.js cubes + stats"] <-->|WebSocket / REST| API[FastAPI server]
  API --> RUN[Race runner]
  RUN --> ENG["Cube engine<br/>+ BFS solver"]
  RUN --> AD[Model adapters]
  AD --> MOCK[MOCK]
  AD --> OLL[Ollama Cloud]
  AD --> OR["OpenRouter<br/>Decisions API + Chat"]
  OR --> SAFE["BudgetGuard + persistent cache<br/>+ request log"]
  RUN --> RES[("results.jsonl")]
  RES --> STATS[Stats dashboard]
```

| Layer | Where it lives | What it does |
|---|---|---|
| UI | `web/` | Pixel-art interface with four live 3D cubes. Each move is animated as a real layer turn, alongside timers, move counters, a live sticker count and medals. |
| Server | `server.py` | Serves the UI, starts races and streams live events over a WebSocket |
| Runner | `runner.py`, `lineup.py` | Runs the race, enforces the limits and saves the results |
| Adapters | `models/mock.py`, `models/ollama.py`, `models/openrouter.py` | Give every model the same `choose_move(state, recent_moves)` interface |
| Budget guard | `models/budget.py` | Keeps persistent counters, and checks and increments them **before** each call |
| Cache | `models/cache.py` | Persistent cache, keyed by model, state, recent moves and options |
| Engine | `engine/cube.py` | Facelet state, the 18 moves, scrambling and sticker geometry |
| Solver | `engine/optimal.py` | BFS to depth 3, the exact-distance check and the optimality gap |
| Stats | `stats.py`, `web/stats.html` | Results table, charts and the answers to the five questions |

---

## 🔒 Protecting the paid API

The OpenRouter key is paid and has a fixed limit, so the protection is enforced in the
**backend** rather than left to good habits.

| Safeguard | Behaviour |
|---|---|
| **Persistent counters** | `data/budget.json` keeps a count for each model and a total, and the counts survive restarts. The guard increments the count **before** each network call, so failed and timed-out requests also count. A call that would go over a cap raises `BudgetExceeded` and is never sent. |
| **Hard caps** | Claude **5**, each decision model **20**, total **65**. The total stays well below the key's limit of 100. |
| **Persistent cache** | `data/cache.json` is checked before every request. A cache hit reuses the stored response, uses no budget and is logged as `cache_hit=true`. Time spent serving cached responses is tracked separately and is not included in the speed statistics. |
| **Retries** | Claude gets none. Decision models get at most one, and only after a timeout or server error. Retries count toward the budget. |
| **Request logging** | Each request is logged before it is sent (model, request hash, budget counters) and after it returns (latency, tokens, cost), both to the terminal and to `data/requests.log`. The API key is never logged. |
| **Live switch** | OpenRouter is only called when `LIVE_OPENROUTER=true`. Development and rehearsals use MOCK and Ollama. |
| **Secrets** | Keys are kept only in `.env`, which git ignores, and never appear in frontend code. |

---

## 🔧 Configuration

Copy `.env.example` to `.env` and fill it in. Never commit `.env`.

| Variable | Purpose | Default |
|---|---|---|
| `OPENROUTER_API_KEY` | OpenRouter key, used only by the backend | empty |
| `LIVE_OPENROUTER` | Must be exactly `true` before any real OpenRouter call is allowed | `false` |
| `OLLAMA_URL` | Ollama server address | `https://ollama.com` |
| `OLLAMA_API_KEY` | Ollama Cloud key | empty |
| `STUDENT_NAME` | Name shown in the badge at the bottom of every page | `Laiba Bint-e-Zia` |
| `ROLL_NO` | Roll number shown in the same badge | `23K-0006` |
| `DATA_DIR` | Folder for counters, cache, logs and results | `data` |
| `MOCK_DELAY` | Range of MOCK "thinking" time, in seconds | `0.5,1.5` |

The model lists, budget caps, limits and reasoning settings are set in `config.py`.

---

## 🗂️ Repository layout

```
.
├── server.py          FastAPI app and WebSocket events
├── runner.py          race runner
├── lineup.py          contestants for each mode
├── stats.py           aggregation and the five answers
├── results.py         results log
├── config.py          settings, models and caps
├── logging_setup.py   request logging
├── engine/
│   ├── cube.py        cube engine
│   └── optimal.py     BFS solver
├── models/
│   ├── base.py        shared prompt, validation and MoveResult
│   ├── openrouter.py  Decisions and chat adapters
│   ├── ollama.py
│   ├── mock.py
│   ├── budget.py      BudgetGuard
│   ├── cache.py       persistent cache
│   └── storage.py
├── web/               index.html, app.js, stats.html, stats.js, style.css
├── scripts/           mock_dry_run.py, ollama_smoke.py
├── sample_results/    saved results from both experiments
├── docs/screenshots/  screenshots used in this README
├── tests/             automated tests
├── requirements.txt
└── .env.example
```

At run time, `data/` (ignored by git) holds `budget.json`, `cache.json`, `results.jsonl` and
`requests.log`.

---

## ✅ Tests

```bash
python -m pytest -q
```

The suite has **129 automated tests**:

- **Engine:** move inverses, group identities and reference strings for the standard layout
- **Solver:** the number of states at each BFS depth, the exact start-state distance and reproducibility
- **Budget guard:** blocks the 6th Claude request and the 66th request overall, uses no budget on
  cache hits, and keeps counters and cache across restarts
- **Adapters and validation:** run against a mocked network, so no test ever calls a real API
- **Runner:** limits, timeouts, and the same start state for every model
- **Statistics and server endpoints**

---

<div align="center"><sub>Laiba Bint-e-Zia · 23K-0006</sub></div>
