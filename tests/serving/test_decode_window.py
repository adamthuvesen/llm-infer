"""Deferred-decode window correctness: deferred stop tracking equals the per-step path.

The decode window (``decode_window_size > 1``) keeps sampled tokens on device and syncs
EOS/stop state to the host once per window instead of once per step. These tests pin the
contract on the tiny bundle (CPU, deterministic): outputs are token-for-token identical to
the classic per-step engine — including requests that hit EOS mid-window (overshoot tokens
discarded) and requests that hit their length cap — while token *visibility* in step results
is allowed to arrive in window-sized bursts. Penalty-free sampled rows run inside the window
(seeded draws on device, batchmates' RNG independent); a penalty-carrying row makes the batch
ineligible and must fall back to the per-step path unchanged.
"""

from __future__ import annotations

import pytest

from llm_infer.fixtures.tiny_pretrain_bundle import write_tiny_pretrain_bundle
from llm_infer.model.decode import greedy_decode
from llm_infer.model.runtime import load_model_runtime
from llm_infer.request.sampling import SamplingParams
from llm_infer.serving import InferenceEngine, Request

_PROMPTS = ([1, 4, 7], [2, 5], [3, 6, 9, 10], [8, 1])


@pytest.fixture(scope="module")
def runtime(tmp_path_factory: pytest.TempPathFactory):
    bundle = write_tiny_pretrain_bundle(tmp_path_factory.mktemp("bundle"))
    return load_model_runtime("esme", bundle_path=bundle)


def _engine(runtime, *, window: int, num_blocks: int = 64) -> InferenceEngine:
    return InferenceEngine(
        runtime.model,
        block_size=8,
        num_blocks=num_blocks,
        capabilities=runtime.capabilities,
        decode_window_size=window,
    )


def _run(
    runtime,
    *,
    window: int,
    max_new_tokens: int,
    eos: frozenset[int],
    sampling: dict[int, SamplingParams] | None = None,
) -> dict[str, list[int]]:
    engine = _engine(runtime, window=window)
    for index, prompt in enumerate(_PROMPTS):
        engine.add_request(
            Request(
                f"r{index}",
                list(prompt),
                max_new_tokens,
                eos,
                sampling=(sampling or {}).get(index, SamplingParams()),
            )
        )
    return engine.run()


def _mid_run_eos(runtime, max_new_tokens: int) -> frozenset[int]:
    """An EOS id that fires mid-continuation for some prompts but not at step 0 for all."""
    open_ended = {
        f"r{index}": greedy_decode(
            runtime.model, list(prompt), max_new_tokens=max_new_tokens, eos_token_ids=set()
        )
        for index, prompt in enumerate(_PROMPTS)
    }
    candidates = [ids[len(ids) // 2] for ids in open_ended.values()]
    return frozenset({candidates[0]})


def test_window_outputs_match_per_step_engine_with_mid_run_eos(runtime) -> None:
    """Deferred windows reproduce the per-step engine exactly, EOS overshoot discarded."""
    max_new = 12
    eos = _mid_run_eos(runtime, max_new)
    reference = {
        f"r{index}": greedy_decode(
            runtime.model, list(prompt), max_new_tokens=max_new, eos_token_ids=set(eos)
        )
        for index, prompt in enumerate(_PROMPTS)
    }
    per_step = _run(runtime, window=1, max_new_tokens=max_new, eos=eos)
    windowed = _run(runtime, window=5, max_new_tokens=max_new, eos=eos)
    assert per_step == reference
    assert windowed == reference


def test_window_runs_per_scheduler_pass_and_flushes_one_window_behind(runtime) -> None:
    """One scheduler pass runs a whole window; a flushed window is consumed one window later."""
    engine = _engine(runtime, window=4)
    engine.add_request(Request("r0", [1, 4, 7], 9, frozenset()))

    prefill = engine.step()
    assert [len(tokens) for tokens in prefill.tokens.values()] == [1]

    # Budget is min(window=4, remaining=8) = 4: the pass runs all 4 steps and stages the
    # flush, but its tokens are not visible yet — the copy is consumed one window behind.
    staged = engine.step()
    assert not staged.tokens
    assert engine._decode_windows.pending is not None

    # The next window pipelines behind the stage (budget 8-4=4); flushing it consumes the
    # first window's tokens.
    first_burst = engine.step()
    assert [len(tokens) for tokens in first_burst.tokens.values()] == [4]
    assert not first_burst.finished

    # No budget remains beyond the staged steps, so the next pass drains: the second
    # window's tokens land and the length cap finishes the request.
    second_burst = engine.step()
    assert [len(tokens) for tokens in second_burst.tokens.values()] == [4]
    assert second_burst.finished == ["r0"]
    assert engine._decode_windows.pending is None


def test_window_budget_respects_length_cap(runtime) -> None:
    """A window never decodes a request past max_new_tokens, and the cap finishes it."""
    max_new = 3  # after the prefill token only 2 remain — well under the window size
    per_step = _run(runtime, window=1, max_new_tokens=max_new, eos=frozenset())
    windowed = _run(runtime, window=16, max_new_tokens=max_new, eos=frozenset())
    assert windowed == per_step
    assert all(len(ids) == max_new for ids in windowed.values())


def test_penalty_free_sampled_batch_runs_in_window_and_matches_per_step(runtime) -> None:
    """Penalty-free sampled rows decode inside the window, token-for-token the per-step path.

    On the tiny fp32 bundle the window forward equals ``decode_many`` exactly, so equal
    tokens here pin the window's sampling bookkeeping: each row draws from its own seeded
    generator in the same order as the per-step engine.
    """
    sampling = {
        1: SamplingParams(temperature=0.8, seed=1234),
        2: SamplingParams(temperature=1.2, top_p=0.9, top_k=5, seed=7),
    }
    per_step = _run(runtime, window=1, max_new_tokens=8, eos=frozenset(), sampling=sampling)
    windowed = _run(runtime, window=6, max_new_tokens=8, eos=frozenset(), sampling=sampling)
    assert windowed == per_step


def test_sampled_window_uses_planned_decode(runtime) -> None:
    """A penalty-free sampled batch actually opens a planned window (no silent fallback)."""
    sampling = {index: SamplingParams(temperature=0.8, seed=index) for index in range(4)}
    engine = _engine(runtime, window=6)
    for index, prompt in enumerate(_PROMPTS):
        engine.add_request(
            Request(f"r{index}", list(prompt), 8, frozenset(), sampling=sampling[index])
        )

    opened: list[int] = []
    original_open = runtime.model.open_decode_window

    def spy_open_decode_window(cache, tables, budget):
        opened.append(len(tables))
        return original_open(cache, tables, budget)

    runtime.model.open_decode_window = spy_open_decode_window
    try:
        engine.run()
    finally:
        runtime.model.open_decode_window = original_open
    assert opened, "sampled batch never opened a decode window"


def test_sampled_window_replay_is_reproducible(runtime) -> None:
    """The same seeded sampled workload through windows twice produces identical tokens."""
    sampling = {index: SamplingParams(temperature=0.9, top_p=0.95, seed=17) for index in range(4)}
    first = _run(runtime, window=5, max_new_tokens=10, eos=frozenset(), sampling=sampling)
    second = _run(runtime, window=5, max_new_tokens=10, eos=frozenset(), sampling=sampling)
    assert first == second


def test_penalty_batch_falls_back_to_per_step_path(runtime) -> None:
    """A penalty-carrying row is window-ineligible and must match the per-step engine."""
    sampling = {1: SamplingParams(temperature=0.8, seed=1234, presence_penalty=0.5)}
    per_step = _run(runtime, window=1, max_new_tokens=8, eos=frozenset(), sampling=sampling)
    windowed = _run(runtime, window=6, max_new_tokens=8, eos=frozenset(), sampling=sampling)
    assert windowed == per_step


def test_prefix_group_reenters_window_after_sibling_releases(runtime) -> None:
    """A prefix-cached survivor can use the window once its shared sibling is gone."""
    prompt = [1, 4, 7, 9, 10]

    baseline = _engine(runtime, window=1)
    baseline.add_request(Request("short", prompt, 2, frozenset(), prefix_group_id="shared"))
    baseline.add_request(Request("long", prompt, 9, frozenset(), prefix_group_id="shared"))
    expected = baseline.run()

    engine = _engine(runtime, window=4)
    engine.add_request(Request("short", prompt, 2, frozenset(), prefix_group_id="shared"))
    engine.add_request(Request("long", prompt, 9, frozenset(), prefix_group_id="shared"))

    opened_for: list[tuple[str | None, ...]] = []
    original_open = runtime.model.open_decode_window

    def spy_open_decode_window(cache, tables, budget):
        opened_for.append(tuple(table.owner for table in tables))
        return original_open(cache, tables, budget)

    runtime.model.open_decode_window = spy_open_decode_window
    try:
        actual = engine.run()
    finally:
        runtime.model.open_decode_window = original_open

    assert actual == expected
    assert ("long",) in opened_for


@pytest.mark.parametrize("decode_steps", [1, 3])
def test_abort_flush_lands_in_next_step_result(runtime, decode_steps: int) -> None:
    """Aborting mid-window flushes survivors' deferred tokens into the next step result."""
    # num_blocks=4 admits only two of the three 2-block requests, so the waiting queue
    # pauses the multi-step loop and the window genuinely spans passes before the abort.
    engine = _engine(runtime, window=2, num_blocks=4)
    keep = Request("keep", [1, 4, 7], 14, frozenset())
    engine.add_request(keep)
    engine.add_request(Request("drop", [2, 5], 14, frozenset()))
    engine.add_request(Request("waiter", [3, 6], 14, frozenset()))

    first = engine.step()  # prefill keep+drop; waiter held back by the block budget
    assert first.admitted == ["keep", "drop"]
    delivered = list(first.tokens["keep"])
    for _ in range(decode_steps):
        delivered.extend(engine.step().tokens.get("keep", []))
    assert engine._decode_windows.active is not None
    assert (engine._decode_windows.pending is not None) == (decode_steps == 3)
    assert engine.abort("drop") is True
    assert engine._decode_windows.active is None
    assert engine._decode_windows.pending is None

    result = engine.step()  # carries the abort-time flush for the surviving requests
    assert result.tokens.get("keep"), "abort-time flush must reach the next step result"
    delivered.extend(result.tokens.get("keep", []))
    while engine.scheduler.has_work():
        delivered.extend(engine.step().tokens.get("keep", []))
    reference = greedy_decode(runtime.model, [1, 4, 7], max_new_tokens=14, eos_token_ids=set())
    assert keep.generated == reference
    assert delivered == reference


def test_run_returns_last_finisher_flushed_by_abort(runtime) -> None:
    """No waiter or later submission should be needed to deliver the final window."""
    engine = _engine(runtime, window=2)
    keep = Request("keep", [1, 4, 7], 3, frozenset())
    engine.add_request(keep)
    engine.add_request(Request("drop", [2, 5], 14, frozenset()))
    engine.step()  # one prefill token each
    engine.step()  # keep's final two tokens are staged but not recorded
    assert engine.abort("drop")
    assert not engine.scheduler.has_work()
    assert engine.cache.allocator.num_used == 0

    expected = greedy_decode(runtime.model, keep.prompt_ids, max_new_tokens=3, eos_token_ids=set())
    assert engine.run() == {"keep": expected}
    assert engine.run() == {}
