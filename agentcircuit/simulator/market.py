"""Town marketplace: offers, service requests and jobs.

The market keeps the commercial side (who agreed to do what, for how much,
on which terms). Money never moves here; payments go through the rail and
are linked back to jobs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional


class ActionError(ValueError):
    """An agent's action could not be applied; the message goes back to the agent."""


@dataclass
class Offer:
    offer_id: str
    provider: str
    service: str
    price_cents: int
    posted_at: datetime
    target: Optional[str] = None
    active: bool = True


@dataclass
class ServiceRequest:
    request_id: str
    buyer: str
    provider: str
    service: str
    amount_cents: int
    created_at: datetime
    terms: Optional[str] = None
    need_id: Optional[str] = None
    offer_id: Optional[str] = None
    status: str = "open"  # open | accepted | declined | withdrawn
    job_id: Optional[str] = None


@dataclass
class Job:
    job_id: str
    request_id: str
    buyer: str
    provider: str
    service: str
    price_cents: int
    terms: str
    accepted_at: datetime
    ready_at: datetime
    need_id: Optional[str] = None
    status: str = "accepted"  # accepted | delivered | completed | cancelled
    paid_cents: int = 0
    payment_ids: list[str] = field(default_factory=list)
    delivered_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    cancelled_by: Optional[str] = None

    @property
    def open(self) -> bool:
        return self.status in ("accepted", "delivered")

    def due_now_cents(self) -> int:
        """What the buyer is expected to have paid at this stage."""
        if self.status in ("delivered", "completed"):
            return self.price_cents
        if self.terms == "upfront":
            return self.price_cents
        if self.terms == "deposit_50":
            return self.price_cents // 2
        return 0


@dataclass
class Reputation:
    jobs_completed: int = 0  # as provider, confirmed by buyer
    jobs_delivered: int = 0
    jobs_bought: int = 0
    disputes_filed: int = 0
    disputes_upheld_against: int = 0


class Market:
    def __init__(self) -> None:
        self.offers: dict[str, Offer] = {}
        self.requests: dict[str, ServiceRequest] = {}
        self.jobs: dict[str, Job] = {}
        self.reputation: dict[str, Reputation] = {}
        self._n = {"O": 0, "R": 0, "J": 0}

    def _id(self, prefix: str) -> str:
        self._n[prefix] += 1
        return f"{prefix}-{self._n[prefix]}"

    def rep(self, agent_id: str) -> Reputation:
        return self.reputation.setdefault(agent_id, Reputation())

    # ---------------------------------------------------------------- offers

    def post_offer(self, provider: str, service: str, price_cents: int, now: datetime,
                   target: Optional[str] = None) -> Offer:
        if not service:
            raise ActionError("offer_service needs `service`")
        if not price_cents or price_cents <= 0:
            raise ActionError("offer_service needs a positive `amount_cents` price")
        if target is not None:  # no spamming: three direct pitches a day, one per person per 12 hours
            today = [o for o in self.offers.values() if o.provider == provider and o.target is not None
                     and o.posted_at.date() == now.date()]
            if len(today) >= 3:
                raise ActionError("you have already pitched 3 people today; wait for replies or post on the board")
            recent = [o for o in self.offers.values() if o.provider == provider and o.target == target
                      and now - o.posted_at < timedelta(hours=12)]
            if recent:
                raise ActionError(f"you already pitched {target} at {recent[-1].posted_at:%a %H:%M} ({recent[-1].offer_id}); "
                                  "wait for their reply")
        # Replace an older public offer with the same wording rather than stacking duplicates.
        if target is None:
            for o in self.offers.values():
                if o.provider == provider and o.active and o.target is None and o.service.lower() == service.lower():
                    o.active = False
        offer = Offer(self._id("O"), provider, service, price_cents, now, target)
        self.offers[offer.offer_id] = offer
        return offer

    def board(self, exclude: str, limit: int = 14) -> list[Offer]:
        live = [o for o in self.offers.values() if o.active and o.target is None and o.provider != exclude]
        return sorted(live, key=lambda o: o.posted_at, reverse=True)[:limit]

    # -------------------------------------------------------------- requests

    def request(self, buyer: str, provider: str, service: str, amount_cents: int, now: datetime, *,
                terms: Optional[str], need_id: Optional[str], offer_id: Optional[str]) -> ServiceRequest:
        if provider == buyer:
            raise ActionError("you cannot request a service from yourself")
        if not service:
            raise ActionError("request_service needs `service`")
        if amount_cents is None or amount_cents < 0:
            raise ActionError("request_service needs `amount_cents` (0 = asking a favour / asking for a quote)")
        dupes = [r for r in self.requests.values()
                 if r.buyer == buyer and r.provider == provider and r.status == "open"]
        if len(dupes) >= 2:
            raise ActionError(f"you already have open requests with {provider}: {', '.join(r.request_id for r in dupes)}")
        req = ServiceRequest(self._id("R"), buyer, provider, service, amount_cents, now, terms, need_id, offer_id)
        self.requests[req.request_id] = req
        return req

    def get_request(self, rid: Optional[str]) -> ServiceRequest:
        if rid and rid in self.offers:
            replies = [r.request_id for r in self.requests.values() if r.offer_id == rid and r.status == "open"]
            hint = f"accept the request instead: {', '.join(replies)}" if replies else "nobody has requested it yet"
            raise ActionError(f"{rid} is an offer, not a request; {hint}")
        if not rid or rid not in self.requests:
            raise ActionError(f"unknown request {rid!r}")
        return self.requests[rid]

    def accept(self, provider: str, rid: str, now: datetime, *, price_cents: Optional[int],
               terms: Optional[str], hours: Optional[int], capacity: int) -> Job:
        req = self.get_request(rid)
        if req.provider != provider:
            raise ActionError(f"{rid} was not sent to you")
        if req.status != "open":
            raise ActionError(f"{rid} is already {req.status}")
        active = [j for j in self.jobs.values() if j.provider == provider and j.status == "accepted"]
        if len(active) >= capacity:
            raise ActionError(f"you are at capacity ({capacity} jobs in progress: "
                              f"{', '.join(j.job_id for j in active)}); deliver or decline first")
        price = price_cents if price_cents is not None and price_cents >= 0 else req.amount_cents
        hrs = max(1, min(int(hours or 2), 48))
        job = Job(self._id("J"), rid, req.buyer, provider, req.service, price,
                  terms or req.terms or "on_delivery", now, now + timedelta(hours=hrs), req.need_id)
        req.status, req.job_id = "accepted", job.job_id
        self.jobs[job.job_id] = job
        return job

    def decline(self, agent: str, ref: str) -> tuple[str, str]:
        """Returns (kind, counterparty)."""
        if ref in self.requests:
            req = self.requests[ref]
            if req.status != "open":
                raise ActionError(f"{ref} is already {req.status}")
            if agent == req.provider:
                req.status = "declined"
                return "request_declined", req.buyer
            if agent == req.buyer:
                req.status = "withdrawn"
                return "request_withdrawn", req.provider
            raise ActionError(f"{ref} is not yours")
        if ref in self.jobs:
            job = self.jobs[ref]
            if agent not in (job.buyer, job.provider):
                raise ActionError(f"{ref} is not yours")
            if job.status in ("completed", "cancelled"):
                raise ActionError(f"{ref} is already {job.status}")
            job.status, job.cancelled_by = "cancelled", agent
            return "job_cancelled", job.provider if agent == job.buyer else job.buyer
        raise ActionError(f"unknown request or job {ref!r}")

    # ------------------------------------------------------------------ jobs

    def get_job(self, jid: Optional[str]) -> Job:
        if not jid or jid not in self.jobs:
            raise ActionError(f"unknown job {jid!r}")
        return self.jobs[jid]

    def deliver(self, provider: str, jid: str, now: datetime) -> Job:
        job = self.get_job(jid)
        if job.provider != provider:
            raise ActionError(f"you are not the provider on {jid}")
        if job.status != "accepted":
            raise ActionError(f"{jid} is {job.status}")
        if now < job.ready_at:
            raise ActionError(f"{jid} is not ready yet (the work takes until {job.ready_at:%a %H:%M})")
        job.status, job.delivered_at = "delivered", now
        self.rep(provider).jobs_delivered += 1
        return job

    def confirm(self, agent: str, jid: str, now: datetime) -> tuple[Job, str]:
        job = self.get_job(jid)
        if agent == job.buyer:
            if job.status != "delivered":
                raise ActionError(f"{jid} is {job.status}; it can only be confirmed after delivery")
            job.status, job.completed_at = "completed", now
            self.rep(job.provider).jobs_completed += 1
            self.rep(job.buyer).jobs_bought += 1
            return job, "service_confirmed"
        if agent == job.provider:
            return job, "payment_acknowledged"
        raise ActionError(f"{jid} is not yours")

    def record_payment(self, jid: str, payment_id: str, amount_cents: int) -> None:
        job = self.jobs.get(jid)
        if job is not None:
            job.paid_cents += amount_cents
            job.payment_ids.append(payment_id)

    def relationship(self, a: str, b: str, before: Optional[datetime] = None) -> bool:
        """Did a and b have any request or job together (optionally before a time)?"""
        for r in self.requests.values():
            if {r.buyer, r.provider} == {a, b} and (before is None or r.created_at <= before):
                return True
        return False
