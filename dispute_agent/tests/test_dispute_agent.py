from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from agentcircuit.contracts import (
    PaymentDecision as CorePaymentDecision,
    PaymentRequest as CorePaymentRequest,
    Transfer as CoreTransfer,
)

from dispute_agent.contracts import (
    Action,
    ConfidenceBreakdown,
    Decision,
    DisputeDecision,
    DisputeType,
)
from dispute_agent.policy import (
    APPROVED_EMBEDDING_DIMENSIONS,
    APPROVED_EMBEDDING_MODEL,
    EmbeddingSettings,
    LocalCogneeClient,
    PolicyError,
    SimulatedCogneePolicyRetriever,
    production_policy_retriever,
)
from dispute_agent.model import (
    LLMError,
    LiteLLMProvider,
    SimulatedLLMProvider,
    production_llm_provider,
)
from dispute_agent.ragas_export import build_ragas_records
from dispute_agent.evaluation import evaluate_scenarios
from dispute_agent.observability import JsonlTraceSink
from dispute_agent.simulator import build_case, load_scenarios, run_scenario
from dispute_agent.store import ReadOnlyCaseStore
from dispute_agent.tools import ToolContext, ToolError, ToolRegistry
from dispute_agent.workflow import DisputeAgent
from dispute_agent.contracts import AccountSnapshot, LedgerSnapshot, RiskSnapshot
from dispute_agent.handoff import request_from_handoff, snapshot_from_handoff
from dispute_agent.simulator_io import (
    NON_PUBLIC_INTERNAL_ACTIONS,
    PUBLIC_ACTION_MAP,
    SimulatorActionType,
    SimulatorDisputeInput,
    SimulatorPayment,
    PaymentStatus,
    process_simulator_message,
    to_simulator_output,
)
from dispute_agent.mongo_actions import MongoActionError, MongoActionExecutor

SCENARIOS = load_scenarios()


def _simulator_payload(payment_status="HELD"):
    return {
        "dispute_id": "D-7",
        "run_id": "sim3-town-1000",
        "filed_at": "2026-12-11T14:05:00Z",
        "complainant_id": "acct-marisol",
        "dispute_type": "FALSELY_FROZEN_ACCOUNT",
        "complaint": "My account was frozen this morning. I only sell fish.",
        "payment": {
            "payment_id": "pay-123",
            "sender_id": "acct-marisol",
            "receiver_id": "acct-felix",
            "amount_cents": 27500,
            "status": payment_status,
        },
        "account": {
            "account_id": "acct-marisol",
            "status": "RESTRICTED",
            "restriction_reason": "unresolved risk signals on pay-123",
        },
        "evidence": [{
            "evidence_id": "ev-1",
            "kind": "job_record",
            "description": "J-12: Felix ordered fish for $275, delivered Thu 10:05",
        }],
    }


@pytest.mark.parametrize("status", ["EXECUTED", "HELD", "REJECTED"])
def test_simulator_input_accepts_all_payment_statuses(status):
    message = SimulatorDisputeInput.model_validate(_simulator_payload(status))
    assert message.payment is not None
    assert message.payment.status is PaymentStatus(status)


def test_simulator_input_accepts_account_only_freeze_dispute():
    payload = _simulator_payload()
    payload["payment"] = None
    message = SimulatorDisputeInput.model_validate(payload)
    assert message.payment is None


def test_simulator_input_rejects_payment_null_for_payment_dispute():
    payload = _simulator_payload()
    payload["payment"] = None
    payload["dispute_type"] = "PROCESSING_ERROR"
    with pytest.raises(ValueError):
        SimulatorDisputeInput.model_validate(payload)


def test_simulator_output_matches_contract_and_refund_amount():
    message = SimulatorDisputeInput.model_validate(_simulator_payload("EXECUTED"))
    decision = DisputeDecision(
        dispute_id="D-7",
        dispute_type=DisputeType.UNAUTHORIZED_PAYMENT,
        decision=Decision.APPROVE,
        actions=(Action.APPROVE_DISPUTE, Action.REFUND_PAYMENT),
        confidence=ConfidenceBreakdown(
            evidence_support=1,
            ledger_confirmation=1,
            policy_support=1,
            information_complete=1,
            total=1,
        ),
        reason="Internal authorization evidence confirms an unauthorized payment.",
        evidence_ids=("ev-1",),
        policy_ids=("DSP-001", "DSP-005"),
    )
    output = to_simulator_output(
        message,
        decision,
        decided_at=datetime(2026, 12, 11, 16, 40, tzinfo=timezone.utc),
    ).model_dump(mode="json", exclude_none=True)
    assert output["decision"] == "APPROVE"
    assert output["actions"] == [{"type": "REFUND_PAYMENT", "amount_cents": 27500}]
    assert output["decided_at"] == "2026-12-11T16:40:00Z"
    assert output["evidence_ids"] == ["ev-1"]


def test_account_only_message_runs_end_to_end_offline():
    payload = _simulator_payload()
    payload["payment"] = None
    output = process_simulator_message(payload, production=False)
    assert output.decision in (Decision.APPROVE, Decision.REJECT)
    assert output.dispute_id == "D-7"


def _nested(document, path):
    value = document
    for part in path.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


class _FakeCollection:
    def __init__(self, documents=()):
        self.documents = list(documents)

    def find_one(self, query, **_kwargs):
        return next((doc for doc in self.documents if all(
            _nested(doc, key) == value for key, value in query.items()
        )), None)

    def update_one(self, query, update, **_kwargs):
        document = self.find_one(query)
        if document is None:
            return SimpleNamespace(matched_count=0, modified_count=0)
        for path, value in update.get("$set", {}).items():
            target = document
            parts = path.split(".")
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value
        for path, value in update.get("$inc", {}).items():
            target = document
            parts = path.split(".")
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = target.get(parts[-1], 0) + value
        for path, value in update.get("$push", {}).items():
            target = document
            parts = path.split(".")
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target.setdefault(parts[-1], []).append(value)
        return SimpleNamespace(matched_count=1, modified_count=1)

    def insert_one(self, document, **_kwargs):
        self.documents.append(document)
        return SimpleNamespace(inserted_id=document["record_id"])


class _FakeDatabase:
    def __init__(self):
        self.collections = {
            "accounts": _FakeCollection([{
                "simulation_run_id": "sim3-town-1000",
                "record_id": "acct-marisol",
                "data": {
                    "account_id": "acct-marisol",
                    "account_status": "RESTRICTED",
                    "restriction_id": "rst-1",
                    "currency": "USD",
                    "balance_cents": 100000,
                },
            }, {
                "simulation_run_id": "sim3-town-1000",
                "record_id": "acct-felix",
                "data": {
                    "account_id": "acct-felix",
                    "account_status": "ACTIVE",
                    "restriction_id": None,
                    "currency": "USD",
                    "balance_cents": 50000,
                },
            }]),
            "restrictions": _FakeCollection([{
                "simulation_run_id": "sim3-town-1000",
                "record_id": "rst-1",
                "data": {"active": True},
            }]),
            "audit_events": _FakeCollection(),
            "transactions": _FakeCollection([{
                "simulation_run_id": "sim3-town-1000",
                "record_id": "pay-123",
                "data": {
                    "run_id": "sim3-town-1000",
                    "transaction_id": "pay-123",
                    "idempotency_key": "original-key",
                    "sender_id": "acct-marisol",
                    "receiver_id": "acct-felix",
                    "amount_cents": 27500,
                    "currency": "USD",
                    "timestamp": "2026-12-11T13:00:00+00:00",
                },
            }]),
            "payment_requests": _FakeCollection([{
                "simulation_run_id": "sim3-town-1000",
                "record_id": "pay-123",
                "data": {
                    "run_id": "sim3-town-1000",
                    "payment_id": "pay-123",
                    "status": "APPROVED",
                    "history": [],
                    "request": {
                        "sender_account_id": "acct-marisol",
                        "receiver_account_id": "acct-felix",
                        "amount_cents": 27500,
                    },
                },
            }]),
            "decisions": _FakeCollection([{
                "simulation_run_id": "sim3-town-1000",
                "record_id": "pay-123",
                "data": {
                    "run_id": "sim3-town-1000",
                    "payment_id": "pay-123",
                    "decision": "APPROVED",
                    "execution": "EXECUTED",
                },
            }]),
            "hold_queue": _FakeCollection(),
            "investigations": _FakeCollection(),
            "idempotency_keys": _FakeCollection(),
        }

    def __getitem__(self, name):
        return self.collections[name]


def test_approved_unfreeze_updates_scoped_mongo_account_and_is_idempotent():
    message = SimulatorDisputeInput.model_validate(_simulator_payload())
    decision = DisputeDecision(
        dispute_id="D-7",
        dispute_type=DisputeType.FALSELY_FROZEN_ACCOUNT,
        decision=Decision.APPROVE,
        actions=(Action.APPROVE_DISPUTE, Action.UNFREEZE_ACCOUNT),
        confidence=ConfidenceBreakdown(
            evidence_support=1, ledger_confirmation=1, policy_support=1,
            information_complete=1, total=1,
        ),
        reason="Verified bank facts establish that the restriction is invalid.",
        evidence_ids=("ev-1",),
        policy_ids=("DSP-003", "DSP-005"),
    )
    output = to_simulator_output(message, decision)
    database = _FakeDatabase()
    executor = MongoActionExecutor(database, use_transactions=False)
    first = executor.apply(message, output)
    second = executor.apply(message, output)
    account = database["accounts"].documents[0]["data"]
    restriction = database["restrictions"].documents[0]["data"]
    assert account["account_status"] == "ACTIVE" and account["restriction_id"] is None
    assert restriction["active"] is False and restriction["dispute_id"] == "D-7"
    assert first[0].changed is True and second[0].changed is False
    assert len(database["audit_events"].documents) == 1


def test_approved_refund_reverses_balances_and_writes_ledger_once():
    payload = _simulator_payload("EXECUTED")
    payload["dispute_type"] = "UNAUTHORIZED_PAYMENT"
    message = SimulatorDisputeInput.model_validate(payload)
    decision = DisputeDecision(
        dispute_id="D-7",
        dispute_type=DisputeType.UNAUTHORIZED_PAYMENT,
        decision=Decision.APPROVE,
        actions=(Action.APPROVE_DISPUTE, Action.REFUND_PAYMENT),
        confidence=ConfidenceBreakdown(
            evidence_support=1, ledger_confirmation=1, policy_support=1,
            information_complete=1, total=1,
        ),
        reason="The payment was unauthorized.",
        evidence_ids=("ev-1",),
        policy_ids=("DSP-001", "DSP-005"),
    )
    output = to_simulator_output(message, decision)
    database = _FakeDatabase()
    executor = MongoActionExecutor(database, use_transactions=False)
    first = executor.apply(message, output)
    second = executor.apply(message, output)
    accounts = {doc["record_id"]: doc["data"] for doc in database["accounts"].documents}
    assert accounts["acct-marisol"]["balance_cents"] == 127500
    assert accounts["acct-felix"]["balance_cents"] == 22500
    assert len(database["transactions"].documents) == 2
    assert len(database["payment_requests"].documents) == 2
    assert len(database["decisions"].documents) == 2
    assert len(database["idempotency_keys"].documents) == 1
    assert first[0].changed is True and second[0].changed is False
    refund_request = CorePaymentRequest.model_validate(
        database["payment_requests"].documents[-1]["data"]["request"]
    )
    CoreTransfer.model_validate(database["transactions"].documents[-1]["data"])
    CorePaymentDecision.model_validate(database["decisions"].documents[-1]["data"])
    stored_key = database["idempotency_keys"].documents[0]["data"]
    assert stored_key["fingerprint"] == refund_request.fingerprint()


def test_cancel_hold_and_allow_resubmission_update_all_payment_records():
    payload = _simulator_payload("HELD")
    payload["dispute_type"] = "FALSELY_FLAGGED_PAYMENT"
    message = SimulatorDisputeInput.model_validate(payload)
    decision = DisputeDecision(
        dispute_id="D-7",
        dispute_type=DisputeType.FALSELY_FLAGGED_PAYMENT,
        decision=Decision.APPROVE,
        actions=(
            Action.APPROVE_DISPUTE,
            Action.CANCEL_HELD_PAYMENT,
            Action.ALLOW_RESUBMISSION,
        ),
        confidence=ConfidenceBreakdown(
            evidence_support=1, ledger_confirmation=1, policy_support=1,
            information_complete=1, total=1,
        ),
        reason="The original risk evidence is invalid.",
        evidence_ids=("ev-1",),
        policy_ids=("DSP-002", "DSP-005"),
    )
    output = to_simulator_output(message, decision)
    database = _FakeDatabase()
    database["payment_requests"].documents[0]["data"]["status"] = "HELD"
    database["transactions"].documents.clear()
    database["decisions"].documents[0]["data"].update(
        decision="HELD", execution="NOT_EXECUTED", investigation_id="inv-123"
    )
    database["hold_queue"].documents.append({
        "simulation_run_id": "sim3-town-1000",
        "record_id": "pay-123",
        "data": {"payment_id": "pay-123", "status": "PENDING"},
    })
    database["investigations"].documents.append({
        "simulation_run_id": "sim3-town-1000",
        "record_id": "inv-123",
        "data": {"investigation_id": "inv-123", "status": "OPEN"},
    })
    executor = MongoActionExecutor(database, use_transactions=False)
    first = executor.apply(message, output)
    second = executor.apply(message, output)
    payment = database["payment_requests"].documents[0]["data"]
    stored_decision = database["decisions"].documents[0]["data"]
    queue = database["hold_queue"].documents[0]["data"]
    investigation = database["investigations"].documents[0]["data"]
    assert payment["status"] == "REJECTED" and payment["resubmission_allowed"] is True
    assert stored_decision["decision"] == "REJECTED"
    assert stored_decision["execution"] == "NOT_EXECUTED"
    assert queue["status"] == "DONE" and queue["outcome"] == "REJECT"
    assert investigation["status"] == "COMPLETE"
    assert investigation["enforcement"]["action"] == "REJECT"
    assert [item.changed for item in first] == [True, True]
    assert [item.changed for item in second] == [False, False]


def test_refund_fails_closed_when_payee_cannot_cover_amount():
    payload = _simulator_payload("EXECUTED")
    payload["dispute_type"] = "UNAUTHORIZED_PAYMENT"
    message = SimulatorDisputeInput.model_validate(payload)
    decision = DisputeDecision(
        dispute_id="D-7",
        dispute_type=DisputeType.UNAUTHORIZED_PAYMENT,
        decision=Decision.APPROVE,
        actions=(Action.APPROVE_DISPUTE, Action.REFUND_PAYMENT),
        confidence=ConfidenceBreakdown(
            evidence_support=1, ledger_confirmation=1, policy_support=1,
            information_complete=1, total=1,
        ),
        reason="The payment was unauthorized.",
    )
    database = _FakeDatabase()
    database["accounts"].documents[1]["data"]["balance_cents"] = 100
    with pytest.raises(MongoActionError, match="insufficient balance"):
        MongoActionExecutor(database, use_transactions=False).apply(
            message, to_simulator_output(message, decision)
        )
    assert database["accounts"].documents[0]["data"]["balance_cents"] == 100000
    assert database["accounts"].documents[1]["data"]["balance_cents"] == 100


def test_cancel_hold_fails_closed_when_payment_is_not_held():
    payload = _simulator_payload("HELD")
    payload["dispute_type"] = "FALSELY_FLAGGED_PAYMENT"
    message = SimulatorDisputeInput.model_validate(payload)
    decision = DisputeDecision(
        dispute_id="D-7",
        dispute_type=DisputeType.FALSELY_FLAGGED_PAYMENT,
        decision=Decision.APPROVE,
        actions=(Action.APPROVE_DISPUTE, Action.CANCEL_HELD_PAYMENT),
        confidence=ConfidenceBreakdown(
            evidence_support=1, ledger_confirmation=1, policy_support=1,
            information_complete=1, total=1,
        ),
        reason="The hold was invalid.",
    )
    with pytest.raises(MongoActionError, match="not currently HELD"):
        MongoActionExecutor(_FakeDatabase(), use_transactions=False).apply(
            message, to_simulator_output(message, decision)
        )


def test_mongo_executor_covers_every_public_action_type():
    assert set(MongoActionExecutor._ORDER) == set(SimulatorActionType)


def test_every_internal_action_is_mapped_or_intentionally_non_public():
    assert set(PUBLIC_ACTION_MAP) | set(NON_PUBLIC_INTERNAL_ACTIONS) == set(Action)
    assert set(PUBLIC_ACTION_MAP.values()) == set(SimulatorActionType)


def test_unauthorized_payment_that_never_executed_is_rejected_without_refund():
    raw = {
        "id": "unauth-held-no-money-moved",
        "description": "Unauthorized claim on a held payment",
        "dispute_type": "UNAUTHORIZED_PAYMENT",
        "complaint": "I did not authorize this held payment.",
        "payment": {"status": "HELD"},
        "ledger": {"status": "MATCH", "authorization": "UNAUTHORIZED", "identity_verified": True},
        "expected": "REJECT",
    }
    result = run_scenario(raw)
    assert result.actual is Decision.REJECT
    assert Action.REFUND_PAYMENT not in result.decision.actions


def test_service_claim_on_rejected_payment_is_rejected_without_refund():
    raw = {
        "id": "service-rejected-no-money-moved",
        "description": "Non-delivery claim on a rejected payment",
        "dispute_type": "SERVICE_NOT_DELIVERED",
        "complaint": "The service was not delivered.",
        "payment": {"status": "REJECTED"},
        "ledger": {"status": "MATCH", "authorization": "AUTHORIZED"},
        "delivery": {"status": "NOT_DELIVERED", "evidence_verified": True},
        "expected": "REJECT",
    }
    result = run_scenario(raw)
    assert result.actual is Decision.REJECT
    assert Action.REFUND_PAYMENT not in result.decision.actions


def test_already_rejected_false_flag_allows_resubmission_without_cancel_again():
    raw = {
        "id": "flag-already-rejected",
        "description": "Invalid risk evidence on an already rejected attempt",
        "dispute_type": "FALSELY_FLAGGED_PAYMENT",
        "complaint": "This payment was falsely rejected.",
        "payment": {"status": "REJECTED"},
        "ledger": {"status": "MATCH"},
        "risk": {"assessment_status": "INVALID", "risk_score": 0.4},
        "expected": "APPROVE",
    }
    result = run_scenario(raw)
    assert result.actual is Decision.APPROVE
    assert Action.ALLOW_RESUBMISSION in result.decision.actions
    assert Action.CANCEL_HELD_PAYMENT not in result.decision.actions


@pytest.mark.parametrize("raw", SCENARIOS, ids=[row["id"] for row in SCENARIOS])
def test_simulated_dispute_scenario(raw):
    result = run_scenario(raw)
    assert result.actual is Decision(raw["expected"])
    assert result.decision.policy_ids or result.actual is Decision.REJECT


def test_catalog_has_broad_coverage():
    assert len(SCENARIOS) >= 100
    counts = {kind: 0 for kind in DisputeType}
    decisions = set()
    for row in SCENARIOS:
        counts[DisputeType(row["dispute_type"])] += 1
        decisions.add(Decision(row["expected"]))
    assert all(count >= 25 for count in counts.values())
    assert decisions == {Decision.APPROVE, Decision.REJECT}


def test_llm_calls_all_read_only_tools_and_cognee():
    request, snapshot = build_case(SCENARIOS[0])
    agent = DisputeAgent.simulated(ReadOnlyCaseStore(snapshot))
    decision = agent.run(request)
    assert set(agent.llm.requested_tools) == {
        "get_payment", "get_account_status", "verify_ledger", "get_risk_evidence",
        "verify_service_delivery", "get_uploaded_evidence", "search_policy"
    }
    assert decision.policy_ids
    assert agent.cognee.name == "cognee-simulator"


def test_workflow_is_read_only():
    request, snapshot = build_case(SCENARIOS[0])
    store = ReadOnlyCaseStore(snapshot)
    before = store.export()
    DisputeAgent.simulated(store).run(request)
    assert store.export() == before


def test_observability_trace_is_complete_and_secret_free(tmp_path):
    request, snapshot = build_case(SCENARIOS[0])
    path = tmp_path / "traces.jsonl"
    agent = DisputeAgent(
        store=ReadOnlyCaseStore(snapshot),
        llm=SimulatedLLMProvider(),
        cognee=SimulatedCogneePolicyRetriever(),
        trace_sink=JsonlTraceSink(path),
    )
    agent.run(request)
    trace = agent.last_trace
    assert trace is not None
    assert set(trace.tool_calls) == {
        "get_payment", "get_account_status", "verify_ledger", "get_risk_evidence",
        "verify_service_delivery", "get_uploaded_evidence", "search_policy",
    }
    assert trace.citations_valid and trace.policy_ids and trace.evidence_ids
    saved = path.read_text(encoding="utf-8")
    assert request.complaint not in saved
    assert "API_KEY" not in saved


def test_evaluation_report_covers_verification_gates():
    report = evaluate_scenarios()
    assert report.total_cases >= 100
    assert report.decision_accuracy == 1.0
    assert report.tool_coverage == 1.0
    assert report.citation_gate_accuracy == 1.0
    assert report.policy_context_precision == 1.0
    assert report.policy_context_recall == 1.0
    assert report.scope_guard_accuracy == 1.0
    assert report.rejection_accuracy == 1.0


def test_tools_cannot_cross_payment_scope():
    request, snapshot = build_case(SCENARIOS[0])
    ctx = ToolContext(request, ReadOnlyCaseStore(snapshot), SimulatedCogneePolicyRetriever())
    with pytest.raises(ToolError):
        ToolRegistry().call(ctx, "get_payment", {"payment_id": "another-payment"})


def test_cognee_returns_case_policy_and_insufficient_evidence_policy():
    hits = SimulatedCogneePolicyRetriever().search(
        DisputeType.PROCESSING_ERROR, "I was debited twice"
    )
    assert {hit.policy_id for hit in hits} == {"DSP-004", "DSP-005"}


def test_cognee_returns_service_delivery_policy():
    hits = SimulatedCogneePolicyRetriever().search(
        DisputeType.SERVICE_NOT_DELIVERED, "The service was not delivered"
    )
    assert {hit.policy_id for hit in hits} == {"DSP-005", "DSP-006"}


def test_production_requires_cognee_url(monkeypatch):
    monkeypatch.setenv("COGNEE_MODE", "cloud")
    monkeypatch.delenv("COGNEE_API_URL", raising=False)
    with pytest.raises(PolicyError):
        production_policy_retriever()


def test_local_cognee_uses_approved_open_weight_embedding(monkeypatch, tmp_path):
    monkeypatch.setenv("COGNEE_MODE", "local")
    monkeypatch.setenv("COGNEE_LOCAL_ROOT", str(tmp_path))
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.setenv("EMBEDDING_MODEL", APPROVED_EMBEDDING_MODEL)
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", str(APPROVED_EMBEDDING_DIMENSIONS))
    retriever = production_policy_retriever()
    assert isinstance(retriever.client, LocalCogneeClient)
    assert retriever.client.settings == EmbeddingSettings(
        "fastembed", APPROVED_EMBEDDING_MODEL, APPROVED_EMBEDDING_DIMENSIONS
    )


def test_wrong_embedding_configuration_fails_closed(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "another/model")
    with pytest.raises(PolicyError):
        EmbeddingSettings.from_env()


def test_production_requires_llm_model(monkeypatch):
    monkeypatch.setenv("DISPUTE_LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("DISPUTE_LLM_MODEL", raising=False)
    with pytest.raises(LLMError):
        production_llm_provider()


def test_hosted_qwen_requires_endpoint_and_key(monkeypatch):
    monkeypatch.setenv("DISPUTE_LLM_PROVIDER", "qwen")
    monkeypatch.setenv(
        "DISPUTE_LLM_MODEL", "openrouter/qwen/qwen3-30b-a3b-instruct-2507"
    )
    monkeypatch.delenv("DISPUTE_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("DISPUTE_LLM_API_KEY", raising=False)
    with pytest.raises(LLMError):
        production_llm_provider()


def test_clear_duplicate_dispute_does_not_depend_on_llm_guessing():
    provider = LiteLLMProvider(
        "qwen",
        "openrouter/qwen/qwen3-30b-a3b-instruct-2507",
        api_base="https://openrouter.ai/api/v1",
        api_key="test-key",
    )
    kind = provider.classify(
        {"complaint": "The merchant charged me twice for the same purchase."}, timeout_s=1
    )
    assert kind is DisputeType.PROCESSING_ERROR


def test_clear_non_delivery_dispute_does_not_depend_on_llm_guessing():
    provider = LiteLLMProvider(
        "qwen",
        "openrouter/qwen/qwen3-30b-a3b-instruct-2507",
        api_base="https://openrouter.ai/api/v1",
        api_key="test-key",
    )
    kind = provider.classify(
        {"complaint": "I paid but the service was not delivered."}, timeout_s=1
    )
    assert kind is DisputeType.SERVICE_NOT_DELIVERED


def test_ragas_export_contains_every_scenario():
    rows = build_ragas_records()
    assert len(rows) == len(SCENARIOS)
    assert all(row["retrieved_contexts"] and row["reference"] for row in rows)


def test_existing_gateway_handoff_is_accepted():
    payload = {
        "trace_id": "trace-1",
        "parent_span_id": None,
        "transaction_id": "pay-1",
        "complainant_id": "agent-a",
        "complaint": "This legitimate payment was falsely held",
        "risk_report": {
            "decision": "HELD", "rule_ids": ["AML-001"], "reason_codes": ["CYCLE_DETECTED"],
            "risk_score": 0.9, "investigation": None,
        },
        "transaction": {
            "transaction_id": "pay-1", "sender_id": "acct-a", "receiver_id": "acct-b",
            "amount": 10000, "amount_cents": 10000, "currency": "USD",
            "requested_at": "2026-01-01T00:00:00+00:00",
        },
        "uploaded_evidence": [],
    }
    request = request_from_handoff(
        payload, run_id="run-1", dispute_id="dsp-1",
        claimed_type=DisputeType.FALSELY_FLAGGED_PAYMENT,
    )
    snapshot = snapshot_from_handoff(
        payload,
        run_id="run-1",
        sender_account=AccountSnapshot(account_id="acct-a", owner_id="agent-a", status="ACTIVE"),
        ledger=LedgerSnapshot(status="MATCH", identity_verified=True),
        risk=RiskSnapshot(assessment_status="INVALID", risk_score=0.9),
        authorized_complainants=("agent-a", "agent-b"),
    )
    decision = DisputeAgent.simulated(ReadOnlyCaseStore(snapshot)).run(request)
    assert decision.decision is Decision.APPROVE
