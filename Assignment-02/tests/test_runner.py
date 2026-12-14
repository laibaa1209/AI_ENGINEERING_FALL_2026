import asyncio
import json

from config import CLAUDE_MODEL, Settings
from engine import cube, optimal
from lineup import DECISION, LLM, Contestant, build_lineup
from models.base import MoveAdapter, MoveResult
from models.budget import BudgetExceeded
from results import load_results
from runner import run_race

FAST = Settings(mock_delay_s=(0.0, 0.001))
STATUSES = {"SOLVED", "RAN OUT OF MOVES", "OUT OF TIME", "BUDGET EXHAUSTED", "ERROR"}


class Scripted(MoveAdapter):
    """Adapter whose behaviour is set by a callable, for edge-case trials."""

    def __init__(self, model_id, behaviour):
        self.model_id, self.behaviour, self.calls = model_id, behaviour, 0

    async def choose_move(self, state, recent_moves):
        self.calls += 1
        return await self.behaviour(self, state)


def collect():
    events = []

    async def emit(event):
        events.append(event)

    return events, emit


def race(lineup, tmp_path, **kw):
    events, emit = collect()
    results = asyncio.run(run_race(lineup, seed=1, mode="mock", emit=emit,
                                   results_path=tmp_path / "results.jsonl", **kw))
    return results, events


def test_mock_race_respects_limits_and_persists(tmp_path):
    lineup = build_lineup("mock", seed=1, settings=FAST)
    results, events = race(lineup, tmp_path)
    assert len(results) == 4
    # Fairness: every contestant gets the identical start state, exactly 3 moves from solved.
    assert len({r.start for r in results}) == 1
    assert {r.shortest_distance for r in results} == {3}
    assert events[0]["start"] == results[0].start
    for r in results:
        assert r.status in STATUSES
        limit = 5 if r.model.endswith(CLAUDE_MODEL) else 20
        assert r.move_count <= limit
        assert r.shortest_distance == 3
        if r.solved:
            assert r.optimality_gap == r.move_count - 3
            assert cube.is_solved(cube.apply_moves(r.start, r.moves))
        else:
            assert r.optimality_gap is None
    saved = load_results(tmp_path / "results.jsonl")
    assert len(saved) == 4 and {s["run_id"] for s in saved} == {results[0].run_id}
    kinds = [e["type"] for e in events]
    assert kinds[0] == "race_start" and kinds[-1] == "race_done"
    assert kinds.count("trial_done") == 4
    json.dumps(events)  # every event is serialisable for the WebSocket


def test_sequential_mode_runs_each_trial(tmp_path):
    results, _ = race(build_lineup("mock", seed=2, settings=FAST), tmp_path, concurrent=False)
    assert len(results) == 4


def test_invalid_outputs_burn_turns_and_are_counted(tmp_path):
    async def bad(self, state):
        return MoveResult(model_id=self.model_id, valid=False, error="invalid_move:'M'",
                          api_call_made=True, live_latency_ms=5.0)

    results, events = race([Contestant("bad", LLM, 5, Scripted("bad", bad))], tmp_path)
    r = results[0]
    assert r.invalid_outputs == 5 and r.api_calls == 5 and r.move_count == 0
    assert r.status == "RAN OUT OF MOVES" and not r.solved
    assert sum(e["type"] == "invalid" for e in events) == 5


def test_trial_stops_immediately_when_solved(tmp_path):
    async def optimal_play(self, state):
        move = optimal.solution(state)[0]
        return MoveResult(model_id=self.model_id, move=move, valid=True, api_call_made=True,
                          live_latency_ms=1.0, cost_usd=0.001)

    adapter = Scripted("opt", optimal_play)
    results, _ = race([Contestant("opt", DECISION, 20, adapter)], tmp_path)
    r = results[0]
    assert r.solved and r.move_count == 3 and r.optimality_gap == 0
    assert adapter.calls == 3 and r.rank == 1
    assert r.total_cost_usd == 0.003 or abs(r.total_cost_usd - 0.003) < 1e-9


def test_time_limit_marks_out_of_time(tmp_path):
    async def slow(self, state):
        await asyncio.sleep(5)

    results, _ = race([Contestant("slow", LLM, 20, Scripted("slow", slow))], tmp_path,
                      time_limit_s=0.1)
    assert results[0].status == "OUT OF TIME" and not results[0].solved


def test_budget_exceeded_stops_only_that_model(tmp_path):
    async def broke(self, state):
        raise BudgetExceeded("cap reached")

    async def fine(self, state):
        return MoveResult(model_id=self.model_id, move=optimal.solution(state)[0], valid=True)

    results, _ = race([Contestant("broke", LLM, 5, Scripted("broke", broke)),
                       Contestant("fine", DECISION, 20, Scripted("fine", fine))], tmp_path)
    assert results[0].status == "BUDGET EXHAUSTED"
    assert results[1].solved


def test_unexpected_error_is_recorded_without_stopping_the_race(tmp_path):
    async def boom(self, state):
        raise RuntimeError("kaboom")

    results, _ = race([Contestant("boom", LLM, 5, Scripted("boom", boom))], tmp_path)
    assert results[0].status == "ERROR" and "kaboom" in results[0].error


def test_warm_up_runs_before_the_race_and_is_never_counted(tmp_path):
    class Warmed(Scripted):
        warmed = 0

        async def warm_up(self):
            Warmed.warmed += 1
            await asyncio.sleep(0.2)  # a slow cold start

    async def optimal_play(self, state):
        return MoveResult(model_id=self.model_id, move=optimal.solution(state)[0], valid=True,
                          api_call_made=True, live_latency_ms=1.0)

    adapter = Warmed("w", optimal_play)
    results, events = race([Contestant("w", LLM, 20, adapter)], tmp_path, warm_up=True)
    kinds = [e["type"] for e in events]
    assert kinds.index("warmup") < kinds.index("race_start")
    assert Warmed.warmed == 1
    r = results[0]
    assert r.api_calls == 3 and len(r.live_latencies_ms) == 3  # warm-up excluded from stats
    assert r.wall_time_ms < 150  # the 200 ms cold start is not in the timed trial


def test_progress_scores_are_tracked(tmp_path):
    async def optimal_play(self, state):
        return MoveResult(model_id=self.model_id, move=optimal.solution(state)[0], valid=True)

    async def wander(self, state):
        return MoveResult(model_id=self.model_id, move="U", valid=True)

    results, events = race([Contestant("opt", DECISION, 20, Scripted("opt", optimal_play)),
                            Contestant("dumb", LLM, 5, Scripted("dumb", wander))], tmp_path)
    opt, dumb = results
    assert 6 <= opt.start_score < 54 and opt.final_score == opt.best_score == 54
    assert 6 <= dumb.final_score <= 54 and dumb.best_score >= max(dumb.start_score, dumb.final_score)
    assert "final_score" in load_results(tmp_path / "results.jsonl")[0]
