from stats import summarize


def rec(model, kind, solved, moves=3, latencies=(100.0,), mode="ollama", **kw):
    base = {
        "model": model, "kind": kind, "mode": mode, "solved": solved, "move_count": moves,
        "optimality_gap": moves - 3 if solved else None, "live_latencies_ms": list(latencies),
        "wall_time_ms": 1000.0, "api_calls": len(latencies), "cache_hits": 0,
        "invalid_outputs": 0, "total_cost_usd": 0.01,
    }
    base.update(kw)
    return base


def test_empty_results_give_placeholder_answers():
    out = summarize([])
    assert out["rows"] == [] and "No results" in out["answers"]["q1"]


def test_table_metrics():
    rows = summarize([
        rec("a", "DECISION MODEL", True, 3, (10.0, 30.0)),
        rec("a", "DECISION MODEL", False, 20, (20.0,)),
    ])["rows"]
    a = rows[0]
    assert a["runs"] == 2 and a["success_rate_pct"] == 50.0
    assert a["avg_live_latency_ms"] == 20.0
    assert a["total_moves"] == 23 and a["avg_moves_solved"] == 3 and a["avg_optimality_gap"] == 0
    assert a["api_calls"] == 3 and a["total_cost_usd"] == 0.02


def test_answers_fast_model_wins():
    data = [rec("fast", "DECISION MODEL", True, 3, (50.0,)) for _ in range(5)] + \
           [rec("llm", "LLM", True, 5, (4000.0,)) for _ in range(5)]
    answers = summarize(data)["answers"]
    assert answers["q1"].startswith("fast")
    assert "fast" in answers["q2"] and "llm" in answers["q2"]  # tie
    assert answers["q3"].startswith("fast")
    assert answers["q4"].startswith("Yes")
    assert answers["q5"].startswith("Fast decision model")
    assert "Caution" not in answers["q5"]


def test_answers_llm_better_and_small_sample_warning():
    data = [rec("fast", "DECISION MODEL", False, 20, (50.0,)),
            rec("llm", "LLM", True, 4, (4000.0,))]
    answers = summarize(data)["answers"]
    assert answers["q4"].startswith("No")
    assert answers["q5"].startswith("Frontier LLM") and "Caution" in answers["q5"]


def test_hybrid_when_gap_is_moderate():
    # 3/6 = 50% vs 4/6 = 66.7%: a 16.7 point gap, below the 20 point "frontier" threshold.
    data = [rec("fast", "DECISION MODEL", s) for s in (True, True, True, False, False, False)] + \
           [rec("llm", "LLM", s, latencies=(3000.0,)) for s in (True, True, True, True, False, False)]
    assert summarize(data)["answers"]["q5"].startswith("Hybrid")


def test_missing_latency_is_worded_not_printed_as_none():
    data = [rec("fast", "DECISION MODEL", True, latencies=()),
            rec("llm", "LLM", False, 20, latencies=())]
    text = summarize(data)["answers"]["q5"]
    assert "None" not in text and "no live latency recorded" in text


def test_mode_filter():
    data = [rec("a", "LLM", True, mode="mock"), rec("a", "LLM", False, mode="ollama")]
    assert summarize(data, "mock")["rows"][0]["runs"] == 1
    assert summarize(data)["rows"][0]["runs"] == 2


def test_progress_columns_and_nobody_solved_answer():
    data = [rec("a", "LLM", False, 20, start_score=30, final_score=40, best_score=44),
            rec("a", "LLM", False, 20, start_score=30, final_score=36, best_score=36),
            rec("b", "DECISION MODEL", False, 20, start_score=30, final_score=28, best_score=31)]
    out = summarize(data)
    a = next(r for r in out["rows"] if r["model"] == "a")
    assert a["avg_progress"] == 8.0 and a["avg_best_progress"] == 10.0
    assert "Nobody solved it" in out["answers"]["q2"] and "a" in out["answers"]["q2"]


def test_old_records_without_scores_still_work():
    out = summarize([rec("old", "LLM", True)])  # rec() has no score fields
    assert out["rows"][0]["avg_progress"] is None
