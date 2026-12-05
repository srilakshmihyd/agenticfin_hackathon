"""What an agent sees when it checks in: a short text for the LLM, plus the
same facts in structured form for the offline mock policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from agentcircuit.simulator.actions import ACTION_GUIDE
from agentcircuit.simulator.market import Job, ServiceRequest
from agentcircuit.simulator.personas import NeedState, TownAgent, directory_text
from agentcircuit.simulator.rail import PaymentRecord
from agentcircuit.simulator.town import REGATTA, SCENE, dollars, fmt_clock, fmt_time

if TYPE_CHECKING:
    from agentcircuit.simulator.engine import Simulation

NEED_GRACE = timedelta(hours=12)


@dataclass
class Observation:
    now: datetime
    system: str
    text: str
    inbox_len: int
    frozen: bool
    balance_cents: int
    needs: list[NeedState] = field(default_factory=list)
    incoming_requests: list[ServiceRequest] = field(default_factory=list)
    provider_jobs: list[Job] = field(default_factory=list)
    buyer_jobs: list[Job] = field(default_factory=list)
    received: list[PaymentRecord] = field(default_factory=list)
    held_jobs: dict[str, str] = field(default_factory=dict)  # job_id -> held/rejected payment id
    open_dispute_keys: set[str] = field(default_factory=set)
    grace: timedelta = timedelta(hours=3)
    board: list = field(default_factory=list)
    backoff_jobs: set[str] = field(default_factory=set)  # last payment attempt failed recently
    # Mock-policy only (stands in for a human reading their statement):
    unrecognized: list[PaymentRecord] = field(default_factory=list)
    suspicious_errors: list[PaymentRecord] = field(default_factory=list)


PLAY_GUIDE = """\
HOW TO PLAY YOURSELF
- Be proactive. At every check-in ask: what moves my goals forward right now? Do not wait to be
  asked. Arrange your needs well before their deadlines. Pitch your services directly to the people
  who probably need them (offer_service with a target) and post on the town board. Follow up on
  requests nobody answered, and go to someone else if a provider is slow, busy or too expensive.
- Do business the way your character would: haggle, counter by accepting at your own price, ask for
  deposits, raise prices when you are in demand, give discounts to loyal customers, refuse bad deals.
- Watch your money like a real person: read your news and account activity, chase anyone who owes
  you, pay what you owe when it is due (unless your character wouldn't), and dispute anything that
  looks wrong: a charge you don't recognise, a double charge, a wrong amount, a legitimate payment
  that was held, a frozen account, or work you paid for that never came.
- Stay realistic: your money and time are limited; don't promise work you can't do, don't pay more
  than you have, and keep in mind what time it is (deliveries need you to be awake and working).
- Write memos and notes in your own voice, short like text messages, and use memos to talk: pitch,
  haggle, reassure, complain, chase. Your voice is a tendency, not a script: vary your wording and
  don't repeat the same catchphrase. No narration, no reasoning, no explanations: just the JSON."""


def system_prompt(agent: TownAgent) -> str:
    return (f"{SCENE}\n\nTOWN DIRECTORY (agent ids):\n{directory_text()}\n\n"
            f"WHO YOU ARE\n{agent.persona_text()}\n\n{PLAY_GUIDE}\n\n{ACTION_GUIDE}")


def _pay_line(p: PaymentRecord, me: str, names: dict[str, str]) -> str:
    if p.sender == me:
        who = f"to {names[p.receiver]} ({p.receiver})"
        amt = dollars(-p.amount_cents)
    else:
        who = f"from {names[p.sender]} ({p.sender})"
        amt = "+" + dollars(p.amount_cents)
    job = f" [{p.job_id}]" if p.job_id else ""
    return f"{fmt_clock(p.at)} {amt} {who} {p.payment_id} \"{p.memo}\"{job}: {p.decision}"


def build(sim: "Simulation", agent: TownAgent) -> Observation:
    now = sim.now
    me = agent.agent_id
    names = sim.names
    market, rail = sim.market, sim.rail
    status = rail.account_status(me)
    hidden_in = sum(p.amount_cents for p in rail.payments.values() if p.receiver == me and p.hidden_from_receiver)
    balance = rail.balance(me) - hidden_in
    frozen = status != "ACTIVE"

    needs = [n for n in agent.need_states.values()
             if n.appears_at <= now and n.status in ("open", "requested", "in_job") and now <= n.due_at + NEED_GRACE]
    incoming = [r for r in market.requests.values() if r.provider == me and r.status == "open"]
    mine_open = [r for r in market.requests.values() if r.buyer == me and r.status == "open"]
    pjobs = [j for j in market.jobs.values() if j.provider == me and j.open]
    bjobs = [j for j in market.jobs.values() if j.buyer == me and j.open]
    visible = [p for p in rail.involving(me) if not (p.receiver == me and p.hidden_from_receiver)]
    visible.sort(key=lambda p: p.at)
    received = [p for p in visible if p.receiver == me and p.decision == "APPROVED" and p.at >= agent.last_seen]
    from agentcircuit.simulator.disputes import DISPUTE_TYPES
    to_category = {v: k for k, v in DISPUTE_TYPES.items()}
    my_disputes = [d for d in sim.disputes.values() if me in d["complainants"]]
    open_d = [d for d in my_disputes if d["status"] == "PENDING"]
    recent_d = [d for d in my_disputes if d["status"] != "PENDING"
                and d.get("decided_at") and now - datetime.fromisoformat(d["decided_at"]) < timedelta(hours=24)]
    keys = set()
    for d in my_disputes:  # pending or decided: nothing to re-file
        req = d["request"]
        keys.update(k for k in ((req.get("payment") or {}).get("payment_id"), req.get("job_id")) if k)
        if d["status"] == "PENDING":
            keys.add(to_category[req["dispute_type"]])

    held_jobs: dict[str, str] = {}
    backoff: set[str] = set()
    for j in bjobs:
        attempts = [rail.payments[pid] for pid in sim.job_attempts.get(j.job_id, [])]
        if attempts and attempts[-1].decision != "APPROVED" and now - attempts[-1].at < timedelta(hours=2):
            backoff.add(j.job_id)
        if attempts and attempts[-1].decision == "HELD" and j.paid_cents < j.due_now_cents():
            held_jobs[j.job_id] = attempts[-1].payment_id

    L: list[str] = []
    to_regatta = (REGATTA - now).total_seconds() / 3600
    when = f"in {to_regatta:.0f}h" if to_regatta > 0 else "underway" if to_regatta > -10 else "over"
    L.append(f"NOW: {fmt_time(now)} in Port Wren. Lantern Regatta: Sat 12 Dec 10:00 ({when}).")
    L.append(f"YOU: {agent.name} ({me}) | account {agent.account_id}: {status} | balance {dollars(balance)}")
    inbox = agent.inbox
    if inbox:
        L.append("\nNEWS SINCE YOUR LAST CHECK:")
        L += [f"- {fmt_clock(n.at)} {n.text}" for n in inbox[-14:]]
    if agent.results:
        L.append("\nRESULTS OF YOUR LAST ACTIONS:")
        L += [f"- {r}" for r in agent.results]
    if needs:
        L.append("\nYOUR NEEDS:")
        for n in needs:
            due = "OVERDUE" if now > n.due_at else f"due {fmt_time(n.due_at)}"
            link = {"open": "not arranged yet", "requested": f"requested ({n.request_id})",
                    "in_job": f"in progress ({n.job_id})"}[n.status]
            L.append(f"- {n.need_id}: {n.need.what}; budget about {dollars(n.need.budget_cents)}; {due}; {link}")
    if incoming:
        L.append("\nREQUESTS WAITING FOR YOUR ANSWER:")
        L += [f"- {r.request_id} from {names[r.buyer]} ({r.buyer}): \"{r.service}\" offering "
              + (dollars(r.amount_cents) if r.amount_cents else "nothing yet (asks you to quote or do it as a favour)")
              + (f", wants terms {r.terms}" if r.terms else "")
              + (f" (in reply to your offer {r.offer_id}; accept with ref {r.request_id})" if r.offer_id else "")
              for r in incoming]
    if mine_open:
        L.append("\nYOUR REQUESTS AWAITING AN ANSWER:")
        L += [f"- {r.request_id} to {r.provider}: \"{r.service}\" {dollars(r.amount_cents)} (sent {fmt_clock(r.created_at)})"
              for r in mine_open]
    if pjobs:
        L.append("\nJOBS YOU ARE DOING FOR OTHERS:")
        for j in pjobs:
            state = ("delivered, waiting for buyer" if j.status == "delivered"
                     else "READY to deliver" if now >= j.ready_at else f"in progress, ready {fmt_clock(j.ready_at)}")
            L.append(f"- {j.job_id} for {names[j.buyer]} ({j.buyer}): \"{j.service}\" {dollars(j.price_cents)}, "
                     f"terms {j.terms}, paid so far {dollars(j.paid_cents)}; {state}")
    if bjobs:
        L.append("\nJOBS YOU ORDERED:")
        for j in bjobs:
            owed = max(0, j.due_now_cents() - j.paid_cents)
            state = "DELIVERED" if j.status == "delivered" else f"in progress, promised by {fmt_clock(j.ready_at)}"
            extra = f"; payment due now {dollars(owed)}" if owed else ""
            if j.job_id in held_jobs:
                extra += f"; your payment {held_jobs[j.job_id]} is HELD (not executed)"
            L.append(f"- {j.job_id} from {names[j.provider]} ({j.provider}): \"{j.service}\" {dollars(j.price_cents)}, "
                     f"terms {j.terms}, you paid {dollars(j.paid_cents)}; {state}{extra}")
    if visible:
        L.append("\nYOUR RECENT ACCOUNT ACTIVITY:")
        L += [f"- {_pay_line(p, me, names)}" for p in visible[-8:]]
    if open_d or recent_d:
        L.append("\nYOUR DISPUTES (one per payment; do not file again about the same payment):")
        for d in open_d:
            req = d["request"]
            about = (req.get("payment") or {}).get("payment_id") or req.get("job_id") or "your account"
            L.append(f"- {d['dispute_id']} {req['dispute_type']} about {about}: under review, decision expected "
                     f"{fmt_clock(d['due_at'])}")
        for d in recent_d:
            resp = d.get("response") or {}
            L.append(f"- {d['dispute_id']} {d['request']['dispute_type']}: {d['status']} "
                     f"{resp.get('decision', '')}: {resp.get('reason', d.get('error', ''))}")
    board = market.board(exclude=me)
    if board:
        L.append("\nTOWN BOARD (recent offers):")
        for o in board:
            rep = market.rep(o.provider)
            L.append(f"- {o.offer_id} {names[o.provider]} ({o.provider}): \"{o.service}\" {dollars(o.price_cents)}"
                     f" [{rep.jobs_completed} jobs completed]")
    direct = [o for o in market.offers.values() if o.target == me and o.active and now - o.posted_at < timedelta(hours=24)]
    if direct:
        L.append("\nOFFERS MADE TO YOU:")
        L += [f"- {o.offer_id} from {names[o.provider]} ({o.provider}): \"{o.service}\" {dollars(o.price_cents)}"
              for o in direct]

    # Mock-policy hints: what a careful person would spot on their statement.
    disputed = {(d["request"].get("payment") or {}).get("payment_id") for d in my_disputes}
    unrecognized = [p for p in visible if p.sender == me and p.unauthorized and p.payment_id not in disputed]
    errors = [p for p in visible if p.sender == me and p.fault and p.decision == "APPROVED" and p.payment_id not in disputed]

    return Observation(now=now, system=sim.system_prompts[me], text="\n".join(L), inbox_len=len(inbox),
                       frozen=frozen, balance_cents=balance, needs=needs, incoming_requests=incoming,
                       provider_jobs=pjobs, buyer_jobs=bjobs, received=received, held_jobs=held_jobs,
                       open_dispute_keys=keys, board=board, backoff_jobs=backoff, unrecognized=unrecognized, suspicious_errors=errors)
