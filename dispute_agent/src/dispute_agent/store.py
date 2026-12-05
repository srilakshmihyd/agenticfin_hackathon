from __future__ import annotations

from copy import deepcopy

from dispute_agent.contracts import AccountSnapshot, CaseSnapshot, PaymentSnapshot


class CaseNotFound(KeyError):
    pass


class ReadOnlyCaseStore:
    """Read-only source of payment facts for one dispute.

    A production adapter can implement the same methods over the payment service.
    The simulator intentionally keeps a deep-copied snapshot so tools cannot mutate it.
    """

    def __init__(self, snapshot: CaseSnapshot, *, run_id: str | None = None) -> None:
        self._snapshot = snapshot.model_copy(deep=True)
        self._run_id = run_id or (snapshot.payment.run_id if snapshot.payment else None)

    def _check_run(self, run_id: str) -> None:
        if self._run_id is not None and run_id != self._run_id:
            raise CaseNotFound("case not found in this run")

    def payment(self, run_id: str, payment_id: str | None) -> PaymentSnapshot:
        self._check_run(run_id)
        if payment_id is None or self._snapshot.payment is None:
            raise CaseNotFound("payment is not part of this account-only dispute")
        p = self._snapshot.payment
        if p.run_id != run_id or p.payment_id != payment_id:
            raise CaseNotFound("payment not found in this run")
        return p.model_copy(deep=True)

    def account(self, run_id: str, payment_id: str, account_id: str) -> AccountSnapshot:
        self.payment(run_id, payment_id)
        for account in self._snapshot.accounts:
            if account.account_id == account_id:
                return account.model_copy(deep=True)
        raise CaseNotFound("account not found")

    def account_by_id(self, run_id: str, account_id: str | None) -> AccountSnapshot:
        self._check_run(run_id)
        if account_id is None:
            raise CaseNotFound("account is missing from this dispute")
        for account in self._snapshot.accounts:
            if account.account_id == account_id:
                return account.model_copy(deep=True)
        raise CaseNotFound("account not found")

    def sender_account(self, run_id: str, payment_id: str) -> AccountSnapshot:
        payment = self.payment(run_id, payment_id)
        return self.account(run_id, payment_id, payment.sender_id)

    def ledger(self, run_id: str, payment_id: str):
        self.payment(run_id, payment_id)
        return self._snapshot.ledger.model_copy(deep=True)

    def risk(self, run_id: str, payment_id: str):
        self.payment(run_id, payment_id)
        return self._snapshot.risk.model_copy(deep=True)

    def delivery(self, run_id: str, payment_id: str):
        self.payment(run_id, payment_id)
        return self._snapshot.delivery.model_copy(deep=True)

    def is_authorized_complainant(
        self, run_id: str, payment_id: str | None, complainant_id: str
    ) -> bool:
        self._check_run(run_id)
        if payment_id is not None:
            self.payment(run_id, payment_id)
        return complainant_id in self._snapshot.authorized_complainants

    def export(self) -> dict:
        """Used by tests to prove the workflow made no changes."""
        return deepcopy(self._snapshot.model_dump(mode="json"))

