"""Aggregate results.jsonl into the stats table and the five assignment answers."""

from statistics import mean

DECISION = "DECISION MODEL"
LLM = "LLM"
SMALL_SAMPLE = 5


def _rows(records: list[dict], mode: str | None) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for r in records:
        if mode and r["mode"] != mode:
            continue
        grouped.setdefault(r["model"], []).append(r)
    rows = []
    for model, runs in grouped.items():
        solved = [r for r in runs if r["solved"]]
        latencies = [x for r in runs for x in r["live_latencies_ms"]]
        gaps = [r["optimality_gap"] for r in solved if r["optimality_gap"] is not None]
        costs = [r["total_cost_usd"] for r in runs if r["total_cost_usd"] is not None]
        scored = [r for r in runs if "final_score" in r]  # older records have no score
        rows.append({
            "model": model,
            "kind": runs[0]["kind"],
            "modes": ", ".join(sorted({r["mode"] for r in runs})),
            "runs": len(runs),
            "solved": len(solved),
            "success_rate_pct": round(100 * len(solved) / len(runs), 1),
            "avg_live_latency_ms": round(mean(latencies), 1) if latencies else None,
            "total_solve_time_s": round(sum(r["wall_time_ms"] for r in runs) / 1000, 2),
            "total_moves": sum(r["move_count"] for r in runs),
            "avg_moves_solved": round(mean(r["move_count"] for r in solved), 2) if solved else None,
            "avg_optimality_gap": round(mean(gaps), 2) if gaps else None,
            "avg_progress": (round(mean(r["final_score"] - r["start_score"] for r in scored), 1)
                             if scored else None),
            "avg_best_progress": (round(mean(r["best_score"] - r["start_score"] for r in scored), 1)
                                  if scored else None),
            "api_calls": sum(r["api_calls"] for r in runs),
            "cache_hits": sum(r["cache_hits"] for r in runs),
            "invalid_outputs": sum(r["invalid_outputs"] for r in runs),
            "total_cost_usd": round(sum(costs), 6) if costs else None,
        })
    return rows


def _fastest(rows: list[dict]) -> dict | None:
    timed = [r for r in rows if r["avg_live_latency_ms"] is not None]
    return min(timed, key=lambda r: r["avg_live_latency_ms"]) if timed else None


def _best_rate(rows: list[dict]) -> dict | None:
    return max(rows, key=lambda r: (r["success_rate_pct"], -(r["avg_optimality_gap"] or 0)),
               default=None)


def build_answers(rows: list[dict]) -> dict[str, str]:
    if not rows:
        return {f"q{i}": "No results yet. Run a benchmark first." for i in range(1, 6)}
    answers: dict[str, str] = {}

    fd = _fastest([r for r in rows if r["kind"] == DECISION])
    answers["q1"] = (f"{fd['model']}: {fd['avg_live_latency_ms']} ms per move over live calls "
                     f"({fd['runs']} runs)." if fd else
                     "No live latency recorded for any decision model (MOCK runs have none).")

    top = max(r["success_rate_pct"] for r in rows)
    names = ", ".join(r["model"] for r in rows if r["success_rate_pct"] == top)
    answers["q2"] = f"{names} at {top}% solve rate."
    if top == 0:
        tracked = [r for r in rows if r["avg_progress"] is not None]
        if tracked:
            c = max(tracked, key=lambda r: r["avg_progress"])
            answers["q2"] += (f" Nobody solved it. Closest by stickers in place: {c['model']} "
                              f"(final {c['avg_progress']:+} vs start, best {c['avg_best_progress']:+}).")

    solvers = [r for r in rows if r["avg_moves_solved"] is not None]
    if solvers:
        s = min(solvers, key=lambda r: (r["avg_moves_solved"], r["avg_optimality_gap"] or 0))
        answers["q3"] = (f"{s['model']}: {s['avg_moves_solved']} moves on average when solved, "
                         f"{s['avg_optimality_gap']} over the optimum.")
    else:
        answers["q3"] = "No model solved the cube yet."

    fastest, best = _fastest(rows), _best_rate(rows)
    if fastest and best:
        if fastest["model"] == best["model"]:
            answers["q4"] = (f"Yes. {fastest['model']} has the lowest latency and the best "
                             f"quality ({best['success_rate_pct']}% solved).")
        else:
            answers["q4"] = (f"No. {fastest['model']} is fastest "
                             f"({fastest['avg_live_latency_ms']} ms) but {best['model']} has the "
                             f"best quality ({best['success_rate_pct']}% solved vs "
                             f"{fastest['success_rate_pct']}%).")
    else:
        answers["q4"] = "Needs live latency data and solve results to compare."

    answers["q5"] = _recommend(rows)
    return answers


def _latency(row: dict) -> str:
    ms = row["avg_live_latency_ms"]
    return f"latency {ms} ms" if ms is not None else "no live latency recorded"


def _recommend(rows: list[dict]) -> str:
    dec = _best_rate([r for r in rows if r["kind"] == DECISION])
    llm = _best_rate([r for r in rows if r["kind"] == LLM])
    if not dec or not llm:
        return "Needs results from both decision models and LLMs to recommend."
    gap = llm["success_rate_pct"] - dec["success_rate_pct"]
    facts = (f"best decision model {dec['model']} solves {dec['success_rate_pct']}% "
             f"({_latency(dec)}); best LLM {llm['model']} solves "
             f"{llm['success_rate_pct']}% ({_latency(llm)})")
    if gap >= 20:
        text = f"Frontier LLM: {facts}."
    elif gap <= 0:
        text = f"Fast decision model: {facts}."
    else:
        text = (f"Hybrid: let the decision model propose each move and fall back to or "
                f"verify with the LLM when it fails: {facts}.")
    runs = min(r["runs"] for r in rows)
    if runs < SMALL_SAMPLE:
        text += f" Caution: only {runs} run(s) per model, so this is exploratory."
    return text


def summarize(records: list[dict], mode: str | None = None) -> dict:
    rows = _rows(records, mode)
    return {"mode": mode, "rows": rows, "answers": build_answers(rows)}
