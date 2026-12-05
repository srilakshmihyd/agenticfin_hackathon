"""The log contract: what emit() writes, what it refuses, and how it is read back."""

import json
import threading

import pytest

from obs import configure, emit, span
from obs.events import Tail, read_events


@pytest.fixture
def log(tmp_path):
    return configure(str(tmp_path / "run.jsonl"), strict=True)


def test_emit_appends_one_json_line_per_event_with_contiguous_seq(log):
    for i in range(3):
        emit("risk", "tx_received", tx_id=f"t{i}")
    lines = open(log).read().splitlines()
    assert [json.loads(line)["seq"] for line in lines] == [0, 1, 2]


def test_trace_id_defaults_to_tx_id_so_teammates_share_a_trace_without_passing_ids(log):
    emit("simulator", "tx_sent", tx_id="t1", src="a", dst="b", amount=5, truth=False)
    emit("risk", "tx_received", tx_id="t1")
    assert {e.trace_id for e in read_events(log)} == {"t1"}


def test_span_records_start_and_end_and_parents_nested_events(log):
    with span("risk", "tx_decision", tx_id="t1") as d:
        child = emit("risk", "check", rule="balance", decision="pass")
        d["decision"] = "approve"
    parent = read_events(log)[-1]
    assert parent.kind == "tx_decision" and parent.t_end_ns > parent.t_start_ns
    assert child.parent_id == parent.span_id and child.tx_id == "t1" and child.trace_id == "t1"
    assert parent.t_start_ns <= child.t_start_ns <= parent.t_end_ns


def test_span_still_emits_and_records_the_error_when_the_block_raises(log):
    with pytest.raises(RuntimeError):
        with span("qwen", "llm_call", tx_id="t1", request={"q": 1}):
            raise RuntimeError("timeout")
    assert "timeout" in read_events(log)[-1].attrs["error"]


def test_raw_llm_request_and_response_bodies_round_trip_unchanged(log):
    req = {"model": "qwen-vl-max", "messages": [{"role": "user", "content": "line1\nline2 é"}]}
    with span("qwen", "llm_call", tx_id="t1", attempt=1, request=req) as q:
        q["response"] = {"choices": [{"message": {"content": '{"amount": 5}'}}]}
    ev = read_events(log)[-1]
    assert ev.request == req and ev.response["choices"][0]["message"]["content"] == '{"amount": 5}'


def test_strict_mode_rejects_unknown_decision_missing_field_and_unknown_field(log):
    with pytest.raises(ValueError, match="decision"):
        emit("risk", "tx_decision", tx_id="t1", decision="approved")
    with pytest.raises(ValueError, match="requires"):
        emit("simulator", "tx_sent", tx_id="t1", src="a", dst="b")
    with pytest.raises(ValueError):
        emit("risk", "tx_received", tx_id="t1", ammount=5)
    assert read_events(log) == []


def test_non_strict_mode_writes_an_obs_error_line_instead_of_raising(tmp_path):
    path = configure(str(tmp_path / "run.jsonl"), strict=False)
    emit("risk", "tx_decision", tx_id="t1", decision="approved")
    (ev,) = read_events(path)
    assert ev.kind == "obs_error" and "decision" in ev.reason and ev.seq == 0


def test_concurrent_emitters_never_interleave_lines_or_skip_seq(log):
    def work(n):
        for i in range(200):
            emit("risk", "tx_received", tx_id=f"t{n}-{i}")

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    events = read_events(log)
    assert [e.seq for e in events] == list(range(1600))
    assert all(e.kind == "tx_received" for e in events)


def test_tail_in_arbitrary_chunks_equals_one_full_read(log, tmp_path):
    for i in range(50):
        emit("risk", "tx_received", tx_id=f"t{i}")
    data = open(log, "rb").read()
    live = str(tmp_path / "live.jsonl")
    tail, seen = Tail(live), []
    with open(live, "wb") as fh:
        for i in range(0, len(data), 97):  # 97 bytes: every write ends mid-line
            fh.write(data[i : i + 97])
            fh.flush()
            seen += tail.poll()
    assert seen == read_events(log)


def test_unparseable_line_is_surfaced_as_obs_error_not_an_exception(log):
    emit("risk", "tx_received", tx_id="t1")
    with open(log, "a") as fh:
        fh.write("{not json}\n")
    assert [e.kind for e in read_events(log)] == ["tx_received", "obs_error"]
