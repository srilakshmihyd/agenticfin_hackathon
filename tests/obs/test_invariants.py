"""Invariants pass on a clean run and each injected fault turns exactly the expected ones red."""

import pytest
from helpers import clean_run, make_run  # noqa: F401  (clean_run is a fixture)

from obs.faults import FAULTS
from obs.invariants import check_all

MONEY = "money conserved"
FREEZE = "no approvals after a freeze"
TERMINAL = "one terminal decision per transaction"
RECEIVED = "events received equal events sent"
CYCLES = "every flagged cycle is backed by logged transactions"
LOG = "log is complete and well-formed"

EXPECTED = {
    "drop_received": {RECEIVED},
    "dup_decision": {TERMINAL},
    "approve_after_freeze": {FREEZE, MONEY},  # an approval the ledger never applied also breaks conservation
    "leak_money": {MONEY},
    "phantom_cycle": {CYCLES},
    "lose_line": {LOG},
}


def failing(events):
    return {c.name for c in check_all(events) if c.ok is False}


def test_clean_run_passes_every_invariant(clean_run):
    _, events = clean_run
    names = (MONEY, FREEZE, TERMINAL, RECEIVED, CYCLES, LOG)
    assert [(c.name, c.ok) for c in check_all(events)] == [(n, True) for n in names]


def test_every_fault_has_an_expectation():
    assert set(EXPECTED) == set(FAULTS)


@pytest.mark.parametrize("fault", sorted(EXPECTED))
def test_fault_turns_exactly_its_invariants_red(fault, tmp_path):
    assert failing(make_run(tmp_path / f"{fault}.jsonl", fault=fault)) == EXPECTED[fault]


def test_run_in_flight_is_pending_not_failed(clean_run):
    _, events = clean_run
    cut = next(i for i, e in enumerate(events) if e.kind == "tx_received" and e.tx_id == "tx000300")
    status = {c.name: c.ok for c in check_all(events[:cut])}  # tx000300 sent, not yet received or decided
    assert status[MONEY] is None and status[TERMINAL] is None and status[RECEIVED] is None
    assert status[FREEZE] is True and status[LOG] is True


def test_missing_decision_fails_once_the_run_has_ended(clean_run):
    _, events = clean_run
    victim = next(e for e in events if e.kind == "tx_decision" and e.decision == "reject")
    assert TERMINAL in failing([e for e in events if e is not victim])


def test_malformed_event_from_a_teammate_fails_log_integrity(tmp_path):
    from obs import configure, emit
    from obs.events import read_events

    path = configure(str(tmp_path / "bad.jsonl"), strict=False)
    emit("risk", "tx_decision", tx_id="t1", decision="APPROVED")
    assert failing(read_events(path)) == {LOG}
