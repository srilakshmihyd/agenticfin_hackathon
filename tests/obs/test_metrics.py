"""Metrics against answers worked out by hand, so a wrong formula cannot hide behind a big run."""

from helpers import ev

from obs import metrics


def test_wilson_matches_hand_computed_values_and_stays_inside_zero_one():
    z2 = 1.96**2
    assert metrics.wilson(5, 10) == [0.5, 0.23659, 0.76341]  # worked by hand: 0.5 +/- 0.26341
    assert metrics.wilson(0, 10) == [0.0, 0.0, round(z2 / (10 + z2), 6)]  # closed form when k = 0
    assert metrics.wilson(10, 10) == [1.0, round(10 / (10 + z2), 6), 1.0]  # closed form when k = n
    assert metrics.wilson(0, 0) is None


def test_percentile_is_nearest_rank_and_always_an_observed_value():
    xs = list(range(1, 101))
    assert [metrics.percentile(xs, q) for q in (50, 95, 99)] == [50, 95, 99]
    assert [metrics.percentile([7, 9], q) for q in (50, 95, 99)] == [7, 9, 9]
    assert metrics.percentile([42], 99) == 42


def test_confusion_counts_agents_frozen_against_agents_the_simulator_labelled_fraud():
    events = [
        ev("tx_sent", "simulator", tx_id="t1", src="f1", dst="f2", amount=1, truth=True, ring_id="r"),
        ev("tx_sent", "simulator", tx_id="t2", src="f2", dst="f3", amount=1, truth=True, ring_id="r"),
        ev("tx_sent", "simulator", tx_id="t3", src="c1", dst="c2", amount=1, truth=False),
        ev("tx_sent", "simulator", tx_id="t4", src="c3", dst="f1", amount=1, truth=False),
        ev("freeze", tx_id="t2", agents=["f1"]),
        ev("freeze", tx_id="t2", agents=["f2"]),
        ev("freeze", tx_id="t3", agents=["c1"]),
    ]
    c = metrics.headline(events)["confusion"]
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (2, 1, 1, 2)
    assert c["precision"][0] == round(2 / 3, 6) and c["recall"][0] == round(2 / 3, 6)


def test_latency_is_self_time_so_the_llm_call_is_not_billed_to_its_parent():
    events = [
        ev("dispute_decision", "dispute", t=0, dur=1000, tx_id="t1", span_id="d", decision="approve_dispute"),
        ev("llm_call", "qwen", t=100, dur=700, tx_id="t1", parent_id="d", request={}),
        ev("validation", "dispute", t=900, tx_id="t1", parent_id="d", decision="valid"),
    ]
    lat = metrics.latency(events)
    assert lat["qwen"] == {"n": 1, "p50": 700, "p95": 700, "p99": 700}
    assert lat["dispute"] == {"n": 1, "p50": 300, "p95": 300, "p99": 300}


def test_time_to_detect_counts_ring_hops_and_keeps_undetected_rings_visible():
    events = [
        ev("tx_sent", "simulator", t=1_000, tx_id="t1", src="a", dst="b", amount=1, truth=True, ring_id="r1"),
        ev("tx_sent", "simulator", t=2_000, tx_id="t2", src="b", dst="c", amount=1, truth=True, ring_id="r1"),
        ev("tx_sent", "simulator", t=3_000, tx_id="t3", src="c", dst="a", amount=1, truth=True, ring_id="r1"),
        ev("freeze", t=3_500, tx_id="t3", agents=["a"]),
        ev("tx_sent", "simulator", t=4_000, tx_id="t4", src="x", dst="y", amount=1, truth=True, ring_id="r2"),
    ]
    rows = metrics.ttd_rows(events)
    assert rows[0] == {"ring_id": "r1", "hops": 3, "tx": 3, "ns": 2_500, "detected_by": "t3"}
    assert rows[1]["tx"] is None
    ttd = metrics.headline(events)["ttd"]
    assert (ttd["rings"], ttd["detected"], ttd["tx_median"], ttd["ns_max"]) == (2, 1, 3, 2_500)


def test_end_to_end_latency_runs_from_send_to_first_terminal_decision():
    events = [
        ev("tx_sent", "simulator", t=100, tx_id="t1", src="a", dst="b", amount=1, truth=False),
        ev("tx_decision", t=150, dur=400, tx_id="t1", decision="approve"),
    ]
    assert metrics.latency(events)["tx_end_to_end"]["p50"] == 450


def test_dispute_matrix_sets_upheld_or_denied_against_the_claims_label_and_leaves_human_review_out():
    def dispute(n, truth, word):
        filed = ev("dispute_filed", "simulator", dispute_id=f"D-{n}", truth=truth)
        return [filed] + ([ev("dispute_decision", "dispute", dispute_id=f"D-{n}", decision=word)] if word else [])

    events = [e for args in (
        (1, True, "refund_payment"), (2, True, "unfreeze_account"), (3, True, "reject_dispute"),  # 2 upheld, 1 denied
        (4, False, "approve_dispute"), (5, False, "keep_frozen"),  # a false claim upheld, a false claim denied
        (6, True, "human_review"), (7, True, None), (8, None, "approve_dispute"),  # none of these is in the matrix
    ) for e in dispute(*args)]
    h = metrics.headline(events)
    assert h["disputes"] == {"decided": 7, "upheld": 4, "denied": 2, "human_review": 1, "labelled": 6, "undecided": 1}
    m = h["confusion_disputes"]
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert (m["precision"][0], m["recall"][0], m["fpr"][0]) == (round(2 / 3, 6), round(2 / 3, 6), 0.5)
