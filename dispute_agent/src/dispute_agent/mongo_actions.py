from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import certifi

from dispute_agent.contracts import Decision
from dispute_agent.simulator_io import (
    SimulatorAction,
    SimulatorActionType,
    SimulatorDisputeInput,
    SimulatorDisputeOutput,
)


class MongoActionError(RuntimeError):
    pass


@dataclass(frozen=True)
class AppliedMongoAction:
    action: SimulatorActionType
    target_id: str
    changed: bool
    audit_id: str


class MongoActionExecutor:
    """Apply approved dispute actions in a scoped, idempotent Mongo transaction."""

    _ORDER = (
        SimulatorActionType.REFUND_PAYMENT,
        SimulatorActionType.UNFREEZE_ACCOUNT,
        SimulatorActionType.CANCEL_HELD_PAYMENT,
        SimulatorActionType.ALLOW_RESUBMISSION,
    )

    def __init__(self, database: Any, *, use_transactions: bool = True) -> None:
        self.database = database
        self.use_transactions = use_transactions

    @classmethod
    def from_env(cls) -> "MongoActionExecutor":
        uri = os.environ.get("MONGODB_URI", "")
        database_name = os.environ.get("MONGODB_DATABASE", "")
        if not uri or not database_name:
            raise MongoActionError("MONGODB_URI and MONGODB_DATABASE are required")
        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise MongoActionError(
                "install the dispute-agent mongo extra: pip install -e 'dispute_agent[mongo]'"
            ) from exc
        client = MongoClient(
            uri,
            tlsCAFile=certifi.where(),
            serverSelectionTimeoutMS=5_000,
        )
        try:
            client.admin.command("ping")
        except Exception as exc:
            raise MongoActionError("MongoDB connection failed") from exc
        return cls(client[database_name])

    @staticmethod
    def _now() -> tuple[datetime, str]:
        value = datetime.now(timezone.utc)
        return value, value.isoformat(timespec="microseconds")

    @staticmethod
    def _options(session: Any) -> dict[str, Any]:
        return {"session": session} if session is not None else {}

    @staticmethod
    def _stable_id(*parts: str, prefix: str) -> str:
        digest = hashlib.sha256("|".join(parts).encode()).hexdigest()[:24]
        return f"{prefix}-{digest}"

    @staticmethod
    def _payment_matches_message(stored: dict[str, Any], message: SimulatorDisputeInput) -> bool:
        if message.payment is None:
            return False
        request = stored.get("data", {}).get("request", {})
        return (
            request.get("sender_account_id") == message.payment.sender_id
            and request.get("receiver_account_id") == message.payment.receiver_id
            and int(request.get("amount_cents", 0)) == message.payment.amount_cents
        )

    def _audit_id(
        self,
        message: SimulatorDisputeInput,
        action: SimulatorActionType,
        target_id: str,
    ) -> str:
        return self._stable_id(
            message.run_id,
            message.dispute_id,
            action.value,
            target_id,
            prefix="dspact",
        )

    def _existing_action(
        self,
        message: SimulatorDisputeInput,
        action: SimulatorActionType,
        target_id: str,
        *,
        session: Any,
    ) -> AppliedMongoAction | None:
        audit_id = self._audit_id(message, action, target_id)
        audit = self.database["audit_events"].find_one(
            {"simulation_run_id": message.run_id, "record_id": audit_id},
            **self._options(session),
        )
        if audit is None:
            return None
        data = audit.get("data", {})
        if (
            data.get("dispute_id") != message.dispute_id
            or data.get("action") != action.value
            or data.get("target_id") != target_id
        ):
            raise MongoActionError("existing audit record does not match this dispute action")
        return AppliedMongoAction(action, target_id, False, audit_id)

    def _record_action(
        self,
        message: SimulatorDisputeInput,
        output: SimulatorDisputeOutput,
        action: SimulatorActionType,
        target_id: str,
        details: dict[str, Any],
        *,
        timestamp: str,
        session: Any,
    ) -> AppliedMongoAction:
        audit_id = self._audit_id(message, action, target_id)
        self.database["audit_events"].insert_one(
            {
                "simulation_run_id": message.run_id,
                "record_id": audit_id,
                "data": {
                    "event_id": audit_id,
                    "run_id": message.run_id,
                    "timestamp": timestamp,
                    "event_type": f"dispute.{action.value.lower()}",
                    "dispute_id": message.dispute_id,
                    "action": action.value,
                    "target_id": target_id,
                    "decision": output.decision.value,
                    "reason": output.reason,
                    **details,
                },
            },
            **self._options(session),
        )
        return AppliedMongoAction(action, target_id, True, audit_id)

    def _unfreeze(
        self,
        message: SimulatorDisputeInput,
        output: SimulatorDisputeOutput,
        *,
        session: Any,
    ) -> AppliedMongoAction:
        action = SimulatorActionType.UNFREEZE_ACCOUNT
        account_id = message.account.account_id
        existing = self._existing_action(message, action, account_id, session=session)
        if existing:
            return existing
        options = self._options(session)
        account_filter = {
            "simulation_run_id": message.run_id,
            "record_id": account_id,
            "data.account_id": account_id,
        }
        account = self.database["accounts"].find_one(account_filter, **options)
        if account is None:
            raise MongoActionError("account was not found in the specified simulation run")
        data = account.get("data", {})
        if data.get("account_status") != "RESTRICTED":
            raise MongoActionError("account is not currently RESTRICTED")
        restriction_id = data.get("restriction_id")
        result = self.database["accounts"].update_one(
            {**account_filter, "data.account_status": "RESTRICTED"},
            {"$set": {"data.account_status": "ACTIVE", "data.restriction_id": None}},
            **options,
        )
        if result.modified_count != 1:
            raise MongoActionError("account changed concurrently; unfreeze was not applied")
        _, timestamp = self._now()
        if restriction_id:
            restriction_result = self.database["restrictions"].update_one(
                {"simulation_run_id": message.run_id, "record_id": restriction_id},
                {"$set": {
                    "data.active": False,
                    "data.lifted_at": timestamp,
                    "data.lifted_by": "dispute-agent",
                    "data.dispute_id": message.dispute_id,
                }},
                **options,
            )
            if restriction_result.matched_count != 1:
                raise MongoActionError("the account restriction record was not found")
        return self._record_action(
            message,
            output,
            action,
            account_id,
            {
                "account_id": account_id,
                "previous_status": "RESTRICTED",
                "new_status": "ACTIVE",
                "restriction_id": restriction_id,
            },
            timestamp=timestamp,
            session=session,
        )

    def _refund(
        self,
        message: SimulatorDisputeInput,
        output: SimulatorDisputeOutput,
        simulator_action: SimulatorAction,
        *,
        session: Any,
    ) -> AppliedMongoAction:
        action = SimulatorActionType.REFUND_PAYMENT
        if message.payment is None or simulator_action.amount_cents is None:
            raise MongoActionError("REFUND_PAYMENT requires an original payment and amount")
        payment_id = message.payment.payment_id
        existing = self._existing_action(message, action, payment_id, session=session)
        if existing:
            return existing
        options = self._options(session)
        original = self.database["transactions"].find_one(
            {"simulation_run_id": message.run_id, "record_id": payment_id},
            **options,
        )
        if original is None:
            raise MongoActionError("only an executed transaction can be refunded")
        tx = original.get("data", {})
        if (
            tx.get("transaction_id") != payment_id
            or tx.get("sender_id") != message.payment.sender_id
            or tx.get("receiver_id") != message.payment.receiver_id
            or int(tx.get("amount_cents", 0)) != message.payment.amount_cents
        ):
            raise MongoActionError("original transaction does not match the dispute input")
        amount = simulator_action.amount_cents
        request_filter = {"simulation_run_id": message.run_id, "record_id": payment_id}
        original_request = self.database["payment_requests"].find_one(request_filter, **options)
        if original_request is None or original_request.get("data", {}).get("status") != "APPROVED":
            raise MongoActionError("original payment is not an executed approved payment")
        already_refunded = int(original_request["data"].get("refunded_cents", 0))
        if amount + already_refunded > message.payment.amount_cents:
            raise MongoActionError("refund would exceed the original payment amount")

        payer_id = message.payment.sender_id
        payee_id = message.payment.receiver_id
        payer_filter = {
            "simulation_run_id": message.run_id,
            "record_id": payer_id,
            "data.account_id": payer_id,
        }
        payee_filter = {
            "simulation_run_id": message.run_id,
            "record_id": payee_id,
            "data.account_id": payee_id,
        }
        payer = self.database["accounts"].find_one(payer_filter, **options)
        payee = self.database["accounts"].find_one(payee_filter, **options)
        if payer is None or payee is None:
            raise MongoActionError("refund account was not found in this simulation run")
        payer_data, payee_data = payer.get("data", {}), payee.get("data", {})
        if payer_data.get("account_status") == "CLOSED" or payee_data.get("account_status") == "CLOSED":
            raise MongoActionError("a closed account cannot participate in a refund")
        if payer_data.get("currency") != tx.get("currency") or payee_data.get("currency") != tx.get("currency"):
            raise MongoActionError("refund account currency does not match the transaction")
        payer_balance = int(payer_data.get("balance_cents", -1))
        payee_balance = int(payee_data.get("balance_cents", -1))
        if payee_balance < amount:
            raise MongoActionError("refund payee has insufficient balance")
        payer_result = self.database["accounts"].update_one(
            {**payer_filter, "data.balance_cents": payer_balance},
            {"$inc": {"data.balance_cents": amount}},
            **options,
        )
        payee_result = self.database["accounts"].update_one(
            {**payee_filter, "data.balance_cents": payee_balance},
            {"$inc": {"data.balance_cents": -amount}},
            **options,
        )
        if payer_result.modified_count != 1 or payee_result.modified_count != 1:
            raise MongoActionError("refund balances changed concurrently")

        _, timestamp = self._now()
        refund_id = self._stable_id(
            message.run_id, message.dispute_id, payment_id, prefix="refund"
        )
        idempotency_key = self._stable_id(
            message.run_id, message.dispute_id, payment_id, prefix="refundkey"
        )
        trace_id = self._stable_id(message.dispute_id, payment_id, prefix="tr")
        request = {
            "run_id": message.run_id,
            "idempotency_key": idempotency_key,
            "trace_id": trace_id,
            "sender_account_id": payee_id,
            "receiver_account_id": payer_id,
            "amount_cents": amount,
            "currency": tx["currency"],
            "memo": f"dispute refund {message.dispute_id}",
            "requested_at": timestamp,
        }
        fingerprint_body = {key: value for key, value in request.items() if key != "trace_id"}
        fingerprint = hashlib.sha256(
            json.dumps(fingerprint_body, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.database["transactions"].insert_one(
            {
                "simulation_run_id": message.run_id,
                "record_id": refund_id,
                "data": {
                    "run_id": message.run_id,
                    "transaction_id": refund_id,
                    "idempotency_key": idempotency_key,
                    "sender_id": payee_id,
                    "receiver_id": payer_id,
                    "amount_cents": amount,
                    "currency": tx["currency"],
                    "timestamp": timestamp,
                },
            },
            **options,
        )
        self.database["payment_requests"].insert_one(
            {
                "simulation_run_id": message.run_id,
                "record_id": refund_id,
                "data": {
                    "run_id": message.run_id,
                    "payment_id": refund_id,
                    "transaction_id": refund_id,
                    "idempotency_key": idempotency_key,
                    "request": request,
                    "status": "APPROVED",
                    "history": [{
                        "from": None,
                        "to": "APPROVED",
                        "action": "DISPUTE_REFUND",
                        "at": timestamp,
                    }],
                },
            },
            **options,
        )
        self.database["decisions"].insert_one(
            {
                "simulation_run_id": message.run_id,
                "record_id": refund_id,
                "data": {
                    "run_id": message.run_id,
                    "payment_id": refund_id,
                    "idempotency_key": idempotency_key,
                    "decision": "APPROVED",
                    "execution": "EXECUTED",
                    "rule_ids": list(output.policy_ids or ()),
                    "reason_codes": ["DISPUTE_REFUND"],
                    "reason": output.reason,
                    "risk_score": 0.0,
                    "investigation_id": None,
                    "transfer_id": refund_id,
                    "decided_at": timestamp,
                },
            },
            **options,
        )
        self.database["idempotency_keys"].insert_one(
            {
                "simulation_run_id": message.run_id,
                "record_id": idempotency_key,
                "data": {
                    "run_id": message.run_id,
                    "idempotency_key": idempotency_key,
                    "fingerprint": fingerprint,
                    "payment_id": refund_id,
                },
            },
            **options,
        )
        request_result = self.database["payment_requests"].update_one(
            request_filter,
            {"$inc": {"data.refunded_cents": amount}, "$set": {
                "data.last_refund_id": refund_id,
                "data.last_refund_at": timestamp,
            }},
            **options,
        )
        if request_result.matched_count != 1:
            raise MongoActionError("original payment disappeared during refund")
        return self._record_action(
            message,
            output,
            action,
            payment_id,
            {
                "original_payment_id": payment_id,
                "refund_payment_id": refund_id,
                "amount_cents": amount,
                "refund_from": payee_id,
                "refund_to": payer_id,
            },
            timestamp=timestamp,
            session=session,
        )

    def _cancel_hold(
        self,
        message: SimulatorDisputeInput,
        output: SimulatorDisputeOutput,
        *,
        session: Any,
    ) -> AppliedMongoAction:
        action = SimulatorActionType.CANCEL_HELD_PAYMENT
        if message.payment is None:
            raise MongoActionError("CANCEL_HELD_PAYMENT requires a payment")
        payment_id = message.payment.payment_id
        existing = self._existing_action(message, action, payment_id, session=session)
        if existing:
            return existing
        options = self._options(session)
        payment_filter = {"simulation_run_id": message.run_id, "record_id": payment_id}
        payment = self.database["payment_requests"].find_one(payment_filter, **options)
        if payment is None or payment.get("data", {}).get("status") != "HELD":
            raise MongoActionError("payment is not currently HELD")
        if not self._payment_matches_message(payment, message):
            raise MongoActionError("held payment does not match the dispute input")
        if self.database["transactions"].find_one(payment_filter, **options) is not None:
            raise MongoActionError("held payment unexpectedly has an executed transaction")
        stored_decision = self.database["decisions"].find_one(payment_filter, **options)
        if stored_decision is None:
            raise MongoActionError("decision record for the held payment was not found")
        stored_decision_data = stored_decision.get("data", {})
        if (
            stored_decision_data.get("decision") != "HELD"
            or stored_decision_data.get("execution") != "NOT_EXECUTED"
        ):
            raise MongoActionError("stored decision is inconsistent with a held payment")
        investigation_id = stored_decision_data.get("investigation_id")
        _, timestamp = self._now()
        payment_result = self.database["payment_requests"].update_one(
            {**payment_filter, "data.status": "HELD"},
            {
                "$set": {"data.status": "REJECTED"},
                "$push": {"data.history": {
                    "from": "HELD",
                    "to": "REJECTED",
                    "action": "DISPUTE_CANCEL_HOLD",
                    "actor": "dispute-agent",
                    "at": timestamp,
                }},
            },
            **options,
        )
        if payment_result.modified_count != 1:
            raise MongoActionError("held payment changed concurrently")
        decision_result = self.database["decisions"].update_one(
            payment_filter,
            {"$set": {
                "data.decision": "REJECTED",
                "data.execution": "NOT_EXECUTED",
                "data.rule_ids": list(output.policy_ids or ()),
                "data.reason_codes": ["DISPUTE_APPROVED"],
                "data.reason": output.reason,
                "data.transfer_id": None,
                "data.decided_at": timestamp,
            }},
            **options,
        )
        if decision_result.matched_count != 1:
            raise MongoActionError("decision record for the held payment was not found")
        queue_result = self.database["hold_queue"].update_one(
            payment_filter,
            {"$set": {
                "data.status": "DONE",
                "data.outcome": "REJECT",
                "data.completed_at": timestamp,
                "data.completed_by": "dispute-agent",
            }},
            **options,
        )
        if queue_result.matched_count != 1:
            raise MongoActionError("hold queue entry for the payment was not found")
        if investigation_id:
            investigation_result = self.database["investigations"].update_one(
                {"simulation_run_id": message.run_id, "record_id": investigation_id},
                {"$set": {
                    "data.status": "COMPLETE",
                    "data.enforcement": {
                        "action": "REJECT",
                        "rule_id": "DSP-002",
                        "reason_code": "DISPUTE_APPROVED",
                        "reason": output.reason,
                        "verified_patterns": [],
                        "evidence_ids": list(output.evidence_ids or ()),
                    },
                    "data.closed_at": timestamp,
                    "data.closed_by": "dispute-agent",
                }},
                **options,
            )
            if investigation_result.matched_count != 1:
                raise MongoActionError("investigation record for the held payment was not found")
        return self._record_action(
            message,
            output,
            action,
            payment_id,
            {"payment_id": payment_id, "previous_status": "HELD", "new_status": "REJECTED"},
            timestamp=timestamp,
            session=session,
        )

    def _allow_resubmission(
        self,
        message: SimulatorDisputeInput,
        output: SimulatorDisputeOutput,
        *,
        session: Any,
    ) -> AppliedMongoAction:
        action = SimulatorActionType.ALLOW_RESUBMISSION
        if message.payment is None:
            raise MongoActionError("ALLOW_RESUBMISSION requires a payment")
        payment_id = message.payment.payment_id
        existing = self._existing_action(message, action, payment_id, session=session)
        if existing:
            return existing
        options = self._options(session)
        payment_filter = {"simulation_run_id": message.run_id, "record_id": payment_id}
        payment = self.database["payment_requests"].find_one(payment_filter, **options)
        if payment is None or payment.get("data", {}).get("status") != "REJECTED":
            raise MongoActionError("resubmission may be allowed only after the old attempt is REJECTED")
        if not self._payment_matches_message(payment, message):
            raise MongoActionError("rejected payment does not match the dispute input")
        _, timestamp = self._now()
        result = self.database["payment_requests"].update_one(
            payment_filter,
            {"$set": {
                "data.resubmission_allowed": True,
                "data.resubmission_authorized_by_dispute": message.dispute_id,
                "data.resubmission_authorized_at": timestamp,
            }},
            **options,
        )
        if result.matched_count != 1:
            raise MongoActionError("payment disappeared while allowing resubmission")
        return self._record_action(
            message,
            output,
            action,
            payment_id,
            {"payment_id": payment_id, "resubmission_allowed": True},
            timestamp=timestamp,
            session=session,
        )

    def _apply_all(
        self,
        message: SimulatorDisputeInput,
        output: SimulatorDisputeOutput,
        *,
        session: Any,
    ) -> tuple[AppliedMongoAction, ...]:
        actions = {item.type: item for item in output.actions}
        applied: list[AppliedMongoAction] = []
        for kind in self._ORDER:
            item = actions.get(kind)
            if item is None:
                continue
            if kind is SimulatorActionType.REFUND_PAYMENT:
                applied.append(self._refund(message, output, item, session=session))
            elif kind is SimulatorActionType.UNFREEZE_ACCOUNT:
                applied.append(self._unfreeze(message, output, session=session))
            elif kind is SimulatorActionType.CANCEL_HELD_PAYMENT:
                applied.append(self._cancel_hold(message, output, session=session))
            elif kind is SimulatorActionType.ALLOW_RESUBMISSION:
                applied.append(self._allow_resubmission(message, output, session=session))
        return tuple(applied)

    def apply(
        self,
        message: SimulatorDisputeInput,
        output: SimulatorDisputeOutput,
    ) -> tuple[AppliedMongoAction, ...]:
        if output.decision is not Decision.APPROVE:
            if output.actions:
                raise MongoActionError("a rejected dispute cannot contain actions")
            return ()
        if output.dispute_id != message.dispute_id:
            raise MongoActionError("output dispute_id does not match the input")
        if not output.actions:
            return ()
        if not self.use_transactions:
            return self._apply_all(message, output, session=None)

        with self.database.client.start_session() as session:
            result = session.with_transaction(
                lambda active_session: self._apply_all(
                    message, output, session=active_session
                )
            )
        return result


def mongo_writes_enabled() -> bool:
    return os.environ.get("DISPUTE_APPLY_MONGO_ACTIONS", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }
