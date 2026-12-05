import pytest

from agentcircuit.risk_payment.tools.registry import ToolContext, ToolError, ToolRegistry

from conftest import RUN, balances, open_accounts, pay


def ctx(repo, clock, run=RUN):
    return ToolContext(repository=repo, run_id=run, investigation_id="inv-1", payment_id="", now=clock())


def call(repo, clock, name, args, run=RUN):
    return ToolRegistry.load().call(ctx(repo, clock, run), name, args, mode="analysis")


@pytest.fixture
def town(service, admin, clock):
    open_accounts(service, admin, ["a", "b", "c", "d"])
    pay(service, clock, "a", "b", 1_000); clock.advance(minutes=5)
    pay(service, clock, "a", "c", 25_000); clock.advance(minutes=5)
    pay(service, clock, "d", "c", 7_000)  # a different sender, so no rapid-movement hold
    return clock


def test_search_transactions_filters(repo, town):
    out = call(repo, town, "search_transactions", {"sender_id": "a"})["result"]
    assert out["count_matched"] == 2 and {t["receiver_id"] for t in out["transfers"]} == {"b", "c"}
    out = call(repo, town, "search_transactions", {"account_id": "c"})["result"]
    assert out["count_matched"] == 2
    out = call(repo, town, "search_transactions", {"account_id": "a", "min_amount_cents": 5_000})["result"]
    assert [t["amount_cents"] for t in out["transfers"]] == [25_000]
    out = call(repo, town, "search_transactions", {"account_id": "a", "max_amount_cents": 5_000})["result"]
    assert [t["amount_cents"] for t in out["transfers"]] == [1_000]
    out = call(repo, town, "search_transactions", {"account_id": "a", "limit": 1})["result"]
    assert out["count_matched"] == 2 and out["shown"] == 1


def test_search_transactions_time_window(repo, town):
    out = call(repo, town, "search_transactions", {"account_id": "a", "since": "2026-12-05T12:03:00Z"})["result"]
    assert [t["amount_cents"] for t in out["transfers"]] == [25_000]
    out = call(repo, town, "search_transactions", {"account_id": "a", "until": "2026-12-05T12:03:00Z"})["result"]
    assert [t["amount_cents"] for t in out["transfers"]] == [1_000]


def test_search_transactions_is_run_scoped_and_validated(repo, town):
    assert call(repo, town, "search_transactions", {"sender_id": "a"}, run="other-run")["result"]["count_matched"] == 0
    for bad in ({}, {"since": "yesterday", "sender_id": "a"}, {"min_amount_cents": 9, "max_amount_cents": 1},
                {"sender_id": "a", "limit": 500}, {"sender_id": "a", "extra": 1}, {"sender_id": "a", "limit": "5"}):
        with pytest.raises(ToolError):
            call(repo, town, "search_transactions", bad)


def test_search_tools_write_nothing_and_issue_internal_evidence(repo, town):
    before = balances(repo, ["a", "b", "c", "d"])
    out = call(repo, town, "search_transactions", {"sender_id": "a"})
    assert balances(repo, ["a", "b", "c", "d"]) == before
    ev = out["evidence"][0]
    assert ev["source"] == "INTERNAL" and ev["status"] == "VERIFIED" and ev["tool"] == "search_transactions"
    with repo.read(RUN) as uow:
        assert uow.find("evidence") == []  # tools only draft evidence; the investigator persists it


SEED = [
    {"event_type": "risk.decision", "decision": "APPROVED", "reason_code": "OK", "transaction_id": "p1",
     "sender_id": "a", "receiver_id": "b", "amount_cents": 1_000, "recorded_at_ns": 3, "data": {"memo": "secret memo"}},
    {"event_type": "ledger.transfer", "decision": "COMPLETED", "reason_code": "OK", "transaction_id": "p1",
     "sender_id": "a", "receiver_id": "b", "amount_cents": 1_000, "recorded_at_ns": 4},
    {"event_type": "ground_truth.label", "decision": "LABEL", "reason_code": "GROUND_TRUTH", "transaction_id": "p1",
     "sender_id": "a", "receiver_id": "b", "recorded_at_ns": 5, "data": {"is_fraud": True, "label": "mule"}},
    {"event_type": "run.summary", "decision": "SUMMARY", "reason_code": "SUMMARY", "recorded_at_ns": 6},
]


def test_search_events_filters_and_never_leaks_labels_or_memos(repo, clock):
    repo.event_log = {RUN: SEED, "other-run": [dict(SEED[0], transaction_id="zzz")]}
    out = call(repo, clock, "search_events", {"account_id": "a"})["result"]
    assert [e["event_type"] for e in out["events"]] == ["ledger.transfer", "risk.decision"]  # newest first
    assert all("data" not in e for e in out["events"])
    assert "secret memo" not in str(out) and "mule" not in str(out) and "is_fraud" not in str(out)
    # excluded types are unreachable even when asked for by name
    assert call(repo, clock, "search_events", {"event_type": "ground_truth.label"})["result"]["events"] == []
    assert call(repo, clock, "search_events", {"event_type": "run.summary"})["result"]["events"] == []
    assert call(repo, clock, "search_events", {"transaction_id": "p1", "event_type": "risk.decision"})["result"]["shown"] == 1
    assert call(repo, clock, "search_events", {"transaction_id": "zzz"})["result"]["events"] == []  # other run not visible


def test_search_events_needs_a_filter_and_is_analysis_only(repo, clock):
    with pytest.raises(ToolError):
        call(repo, clock, "search_events", {})
    reg = ToolRegistry.load()
    new = {"search_transactions", "search_events"}
    assert new <= {s.name for s in reg.available("analysis")}
    assert not new & {s.name for s in reg.available("live")} and not new & {s.name for s in reg.available("batch")}


def test_search_events_mongo_filter_shape(monkeypatch):
    """The Mongo path builds a run-scoped filter that excludes labels, and projects whitelisted fields only."""
    from agentcircuit.shared.repository import MongoRepository, EVENT_SEARCH_FIELDS

    seen = {}

    class Cur(list):
        def sort(self, *a): seen["sort"] = a; return self
        def limit(self, n): seen["limit"] = n; return self

    class Coll:
        def find(self, flt, proj): seen["flt"], seen["proj"] = flt, proj; return Cur()

    repo = object.__new__(MongoRepository)
    repo._db = {"sim_event_log": Coll()}
    repo._PyMongoError = Exception
    repo.find_events("run-9", account_id="a", event_type="risk.decision", limit=7)
    assert seen["flt"]["run_id"] == "run-9" and seen["flt"]["event_type"] == "risk.decision"
    assert seen["flt"]["$or"] == [{"sender_id": "a"}, {"receiver_id": "a"}] and seen["limit"] == 7
    assert "data" not in seen["proj"] and set(EVENT_SEARCH_FIELDS) <= set(seen["proj"])
    repo.find_events("run-9", transaction_id="p1")
    assert "ground_truth.label" in seen["flt"]["event_type"]["$nin"] and "run.summary" in seen["flt"]["event_type"]["$nin"]
    repo.find_events("run-9", event_type="ground_truth.label")
    assert seen["flt"]["event_type"] == {"$in": []}
