import json

from src.stream_usage import StreamUsageTracker


def event(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode() + b"\n\n"


def delta(text: str, completion: int, index: int = 0, prompt: int = 31, **usage) -> dict:
    return {
        "choices": [{"index": index, "delta": {"content": text}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, **usage},
    }


FINAL = {"choices": [], "usage": {"prompt_tokens": 31, "completion_tokens": 2}}
DONE = b"data: [DONE]\n\n"


def without_usage(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if k != "usage"}


def totals(tracker: StreamUsageTracker) -> tuple[int, int, int] | None:
    usage = tracker.interrupted_usage()
    return usage and (usage.input_tokens, usage.output_tokens, usage.cached_tokens)


def test_usage_is_stripped_from_deltas_and_kept_on_the_final_chunk():
    tracker = StreamUsageTracker(strip=True)
    raw = event(delta("héé", 1)) + event(delta("🙂", 2)) + event(FINAL) + DONE
    expected = event(without_usage(delta("héé", 1))) + event(without_usage(delta("🙂", 2))) + event(FINAL) + DONE
    assert tracker.feed(raw) + tracker.flush() == expected


def test_output_does_not_depend_on_how_the_bytes_are_split():
    raw = event(delta("héé", 1)) + event(delta("🙂", 2)) + event(FINAL) + DONE
    whole = StreamUsageTracker(strip=True)
    expected = whole.feed(raw) + whole.flush()
    for size in range(1, len(raw)):
        tracker = StreamUsageTracker(strip=True)
        out = b"".join(tracker.feed(raw[i : i + size]) for i in range(0, len(raw), size)) + tracker.flush()
        assert out == expected, size


def test_complete_event_is_forwarded_without_waiting_for_the_next_one():
    tracker = StreamUsageTracker(strip=True)
    assert tracker.feed(event(delta("a", 1))) == event(without_usage(delta("a", 1)))


def test_nothing_is_rewritten_without_strip():
    tracker = StreamUsageTracker(strip=False)
    raw = event(delta("a", 1)) + event(FINAL) + DONE
    assert tracker.feed(raw) + tracker.flush() == raw


def test_unrelated_lines_pass_through_untouched():
    tracker = StreamUsageTracker(strip=True)
    raw = (
        b": ping\r\n\r\n"
        b'data: {"choices": [{"delta": {"content": "\\"usage\\": {}"}}], "usage": null}\n\n'
        b'data: {"usage": not json}\n\n'
        b"trailing"
    )
    assert tracker.feed(raw) + tracker.flush() == raw


def test_llamacpp_last_chunk_keeps_its_usage():
    # llama.cpp may put usage and timings on the chunk carrying finish_reason, with no chunk after it.
    tracker = StreamUsageTracker(strip=True)
    raw = event({**delta("", 2), "timings": {"prompt_n": 31, "predicted_n": 2}})
    assert tracker.feed(raw) == raw
    assert totals(tracker) is None


def test_interrupted_usage_is_the_latest_running_total():
    tracker = StreamUsageTracker(strip=True)
    tracker.feed(event(delta("", 0, prompt_tokens_details={"cached_tokens": 16})) + event(delta("a", 5)))
    assert totals(tracker) == (31, 5, 16)


def test_interrupted_usage_sums_choices_and_counts_their_shared_prompt_once():
    tracker = StreamUsageTracker(strip=True, choices_per_prompt=2)
    tracker.feed(event(delta("a", 3, index=0)) + event(delta("b", 4, index=1)) + event(delta("a", 5, index=0)))
    assert totals(tracker) == (31, 9, 0)


def test_interrupted_usage_sums_batched_prompts():
    # v1/completions with several prompts: index = prompt_index * n + choice
    tracker = StreamUsageTracker(strip=True, choices_per_prompt=2)
    tracker.feed(event(delta("a", 3, index=1, prompt=10)) + event(delta("b", 4, index=2, prompt=20)))
    assert totals(tracker) == (30, 7, 0)


def test_no_interrupted_usage_before_the_first_chunk_or_after_the_final_one():
    tracker = StreamUsageTracker(strip=True)
    assert totals(tracker) is None
    tracker.feed(event(delta("a", 1)) + event(FINAL))
    assert totals(tracker) is None


def test_error_event_marks_the_stream_failed():
    tracker = StreamUsageTracker(strip=True)
    raw = event({"error": {"message": "engine died", "code": 500}})
    assert not tracker.failed
    assert tracker.feed(raw) == raw
    assert tracker.failed


def test_unexpected_shapes_never_break_the_stream():
    tracker = StreamUsageTracker(strip=True)
    raw = (
        b'data: {"choices":["x"],"usage":{"prompt_tokens":1}}\n\n'
        b'data: {"choices":[{"index":0}],"usage":{"completion_tokens":"many"}}\n\n'
        b'data: {"choices":[{"delta":{"content":"\\ud83d"}}],"usage":{"prompt_tokens":1}}\n\n'
    )
    assert tracker.feed(raw) == raw
