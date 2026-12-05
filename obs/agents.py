"""What each of the three agents did in one run, and what passed between them.

Pure functions of the event list, like metrics.py. The dashboard's risk,
dispute and combined pages only format what these return. The town simulator's
own page reads the simulator's log instead (obs/town.py).

Definitions:
- A LANE is one of the three agents. Every component in the log belongs to
  exactly one: the simulator; risk management (the gateway, its graph checks,
  the investigator and the investigator's model); the dispute agent (and the
  model it calls).
- A payment's CLASS is the simulator's label: fraud, error (an injected
  processing fault) or legit. WHAT narrows it to the fraud scheme. A refund the
  dispute desk orders is labelled legit with scheme dispute_refund; it is kept
  on its own row, because it is the bank's own money movement and not a
  customer's payment.
- A payment's PATH is its decisions in order (HELD->REJECTED is a hold that an
  investigation or a reviewer later closed). It is BLOCKED when its last
  decision is anything but approve. A hold is never released, so a held
  payment is blocked whether or not anyone has closed it yet.
- Dollars are the amounts on the tx_sent events. "Let through" is the money of
  payments labelled fraud whose last decision is approve.
- A SIGNAL is a detector named on the first decision of a payment that was not
  approved outright. One payment can carry several.
- A dispute is UPHELD or DENIED as in metrics.py. It is RIGHT when it was
  upheld and the simulator says the claim is true, or denied and the claim is
  false; human review and unlabelled disputes are neither.
- A REMEDY is what an upheld dispute sets in motion: a refund is a new payment
  that goes through risk management like any other, and it only reaches the
  customer if risk approves it.

- WHO DECIDED. A decision belongs to the reviewer role when its reason code is
  one the gateway writes only for a caller holding the reviewer or admin role
  (REVIEWER_CODES; closing a held payment, restricting or recovering an
  account). A dispute sent to human review is escalated. Every other decision
  was made by an agent with no human in it. An investigation is advice, not a
  decision, so it is counted under the budget and not here. Who holds the reviewer role in a
  run (a person, or the simulator's stand-in compliance desk) is not in the
  log, so this says which decisions NEEDED that role, not who filled it.
- A LIMIT is a rule that bounds what an agent may do by itself. Each is judged
  from the log: HELD, BROKEN, or not judged when the run never exercised it.
- TOOLS are what the run itself reports calling. Nothing is listed because the
  code could call it.

What proves it: reconcile_payments() compares the class-by-path counts with
the table in the simulator's summary.json, which the simulator computes from
its own payment records and not from the log.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from obs import metrics
from obs.events import Event
from obs.invariants import Check
from obs.provenance import key

LANES = ("Town simulator", "Risk management", "Dispute agent")
LANE = {"simulator": LANES[0], "risk": LANES[1], "graph": LANES[1], "investigator": LANES[1], "llm": LANES[1],
        "dispute": LANES[2], "qwen": LANES[2], "gemini": LANES[2]}
PATH = {"approve": "APPROVED", "reject": "REJECTED", "hold": "HELD"}
REFUND = "dispute_refund"
REVIEWER_CODES = {"REVIEWER_ACTION", "RESTRICTION_ATTESTED"}
REVIEWER = "Reviewer role"
# The remedies a dispute decision can order, as the simulator names them, in words for the page.
ORDERS = {"REFUND_PAYMENT": "refund", "UNFREEZE_ACCOUNT": "unfreeze the account",
          "CANCEL_HELD_PAYMENT": "cancel the held payment", "ALLOW_RESUBMISSION": "let the sender pay again"}
# The simulator's first dispute schema named the remedy in the decision word itself.
OLD_ORDERS = {"refund_payment": "REFUND_PAYMENT", "unfreeze_account": "UNFREEZE_ACCOUNT"}


def _data(e: Event) -> dict:
    return e.attrs.get("data") or {}


def orders(e: Event) -> list[dict]:
    """What a dispute decision ordered, as the simulator's actions: [{"type": ..., "amount_cents": ...}].
    The current schema lists them in data.actions under approve_dispute; the first one said refund_payment or
    unfreeze_account, with the refund in data.refund_cents."""
    data = _data(e)
    if "actions" in data:
        return [a for a in data["actions"] or [] if isinstance(a, dict)]
    kind = OLD_ORDERS.get(e.decision)
    return [{"type": kind, "amount_cents": data.get("refund_cents")}] if kind else []


def followed(e: Event) -> list[str]:
    """What a dispute decision set in motion, verbatim from the simulator: data.applied, or data.notes before it."""
    data = _data(e)
    return [str(x) for x in (data["applied"] if "applied" in data else data.get("notes")) or []]


def _order_words(e: Event) -> list[str]:
    return [f"{ORDERS.get(a.get('type'), a.get('type'))}"
            + (f" ${a['amount_cents'] / 100:,.2f}" if a.get("type") == "REFUND_PAYMENT" and a.get("amount_cents") else "")
            for a in orders(e)]


def _klass(e: Event) -> tuple[str | None, str | None]:
    """(class, what) of a sent payment, in the simulator's own words. (None, None) when it carries no label."""
    label = e.attrs.get("label") or {}
    if e.truth is None and not label:
        return None, None
    klass = label.get("label") or ("fraud" if e.truth else "legit")
    return klass, label.get("scheme") or klass


def _decisions(events: list[Event]) -> dict[str, list[Event]]:
    out: dict[str, list[Event]] = defaultdict(list)
    for e in events:
        if e.kind == "tx_decision":
            out[e.tx_id].append(e)
    return out


def _money(rows: list[dict]) -> dict:
    return {"n": len(rows), "amount": round(sum(r["amount"] for r in rows), 2)}


def payments(events: list[Event]) -> list[dict]:
    """One row per sent payment: its label, its path and where it ended."""
    decisions = _decisions(events)
    out = []
    for e in events:
        if e.kind != "tx_sent":
            continue
        ds = decisions.get(e.tx_id, [])
        klass, what = _klass(e)
        out.append({"tx": e.tx_id, "amount": e.amount or 0.0, "class": klass, "what": what,
                    "initiated_by": (e.attrs.get("label") or {}).get("initiated_by"),
                    "path": "->".join(PATH.get(d.decision, str(d.decision)) for d in ds) or None,
                    "first": ds[0] if ds else None, "last": ds[-1] if ds else None,
                    "approved": bool(ds) and ds[-1].decision == "approve",
                    "blocked": bool(ds) and ds[-1].decision != "approve"})
    return out


def risk(events: list[Event]) -> dict:
    pays = payments(events)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for p in pays:
        groups[(p["class"], p["what"].split(":")[0] if p["what"] else None)].append(p)
    order = {"fraud": 0, "error": 1, "legit": 2, None: 3}
    by_truth = [{"class": klass, "what": what, **_money(rows),
                 "approved": _money([p for p in rows if p["approved"]]),
                 "blocked": _money([p for p in rows if p["blocked"]]),
                 "undecided": _money([p for p in rows if not p["path"]])}
                for (klass, what), rows in sorted(groups.items(), key=lambda kv: (order.get(kv[0][0], 3), str(kv[0][1])))]

    def total(pick) -> dict:
        """Blocked is held or rejected: no money moved either way. The split says how many are final."""
        rows = [p for p in pays if pick(p)]
        return {**_money(rows), "approved": _money([p for p in rows if p["approved"]]),
                "blocked": _money([p for p in rows if p["blocked"]]),
                "rejected": _money([p for p in rows if p["blocked"] and p["last"].decision == "reject"]),
                "held": _money([p for p in rows if p["blocked"] and p["last"].decision == "hold"])}

    outcomes: dict[tuple, list[dict]] = defaultdict(list)
    for p in pays:
        if p["last"]:
            outcomes[(p["path"], p["last"].rule)].append(p)
    signals: dict[str, Counter] = defaultdict(Counter)
    for p in pays:
        first = p["first"]
        if first and first.decision != "approve":
            named = [s.get("detector") for s in _data(first).get("signals") or [] if isinstance(s, dict)]
            for name in set(named) - {None}:
                signals[name][p["class"] or "unlabelled"] += 1

    steps = Counter(e.attrs.get("event_type") for e in events)
    fraud_agents = {a for e in events if e.kind == "tx_sent" and e.truth
                    for a in e.attrs.get("fraud_agents", (e.src, e.dst))}
    labelled = any(e.kind == "tx_sent" and e.truth is not None for e in events)
    t0 = min((e.t_start_ns for e in events if e.pid >= 0), default=0)
    released = {a for e in events if e.kind == "unfreeze" for a in e.agents}
    return {
        "by_truth": by_truth,
        "totals": {"fraud": total(lambda p: p["class"] == "fraud"),
                   "customers": total(lambda p: p["class"] == "legit" and p["what"] != REFUND),
                   # Money the dispute desk ordered back. Risk management decides these like any payment, so a
                   # blocked refund is the two agents undoing each other.
                   "refunds": total(lambda p: p["what"] == REFUND),
                   "all": total(lambda p: True)},
        "outcomes": sorted(({"path": path, "rule": rule, **_money(rows),
                             "reason": Counter(p["last"].reason for p in rows).most_common(1)[0][0]}
                            for (path, rule), rows in outcomes.items()), key=lambda r: -r["n"]),
        "signals": sorted(({"signal": name, "fired": sum(c.values()), "fraud": c["fraud"], "error": c["error"],
                            "legit": c["legit"], "unlabelled": c["unlabelled"]} for name, c in signals.items()),
                          key=lambda r: -r["fired"]),
        "investigations": {
            "held": sum(p["first"] is not None and p["first"].decision == "hold" for p in pays),
            "reports": steps["investigation.report"],
            "recommendations": dict(Counter(_data(e).get("recommendation") for e in events
                                            if e.attrs.get("event_type") == "investigation.report")),
            "enforcement": dict(Counter(f"{e.decision} ({e.attrs.get('reason_code')})" for e in events
                                        if e.attrs.get("event_type") == "enforcement.decision")),
            "tools": dict(Counter(_data(e).get("tool") for e in events
                                  if e.attrs.get("event_type") == "investigation.tool")),
            "models": sorted({str(_data(e)["model"]) for e in events
                              if e.attrs.get("event_type") == "investigation.node" and _data(e).get("model")}),
        },
        "freezes": [{"agent": a, "at_ns": e.t_end_ns - t0, "rule": e.rule, "reason": e.reason, "key": key(e),
                     "fraud": (a in fraud_agents) if labelled else None, "released": a in released}
                    for e in events if e.kind == "freeze" for a in e.agents],
        "paths": _paths(pays),
    }


def _paths(pays: list[dict]) -> dict[str, dict[str, int]]:
    """Scheme (or label) -> path -> count, over customers' and attackers' payments: the table summary.json holds."""
    out: dict[str, Counter] = defaultdict(Counter)
    for p in pays:
        if p["what"] and p["path"] and p["initiated_by"] != "bank":
            out[p["what"]][p["path"]] += 1
    return {what: dict(c) for what, c in out.items()}


def disputes(events: list[Event]) -> dict:
    filed = {e.dispute_id: e for e in events if e.kind == "dispute_filed"}
    ruling = {e.dispute_id or e.span_id: e for e in events if e.kind == "dispute_decision"}
    calls = [e for e in events if e.kind == "llm_call" and LANE.get(e.component) == LANES[2]]
    rows = []
    for d in list(dict.fromkeys([*filed, *ruling])):
        f, r = filed.get(d), ruling.get(d)
        claim = f.truth if f else None
        word = r.decision if r else None
        upheld = True if word in metrics.UPHELD else False if word in metrics.DENIED else None
        rows.append({"id": d, "key": key(r or f), "claim": claim, "decision": word,
                     "verdict": {True: "upheld", False: "denied"}.get(upheld) or
                                ("sent to a human" if word == "human_review" else None),
                     "category": _data(f).get("category") if f else _data(r).get("category") if r else None,
                     "reason": r.reason if r else None, "ordered": _order_words(r) if r else [],
                     "followed": followed(r) if r else [],
                     "right": None if claim is None or upheld is None else claim == upheld})
    cats: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        c = cats[row["category"] or "not recorded"]
        c["filed"] += 1
        c["claim true"] += row["claim"] is True
        c["upheld"] += row["decision"] in metrics.UPHELD
        c["denied"] += row["decision"] in metrics.DENIED
        c["human review"] += row["decision"] == "human_review"
        c["undecided"] += row["decision"] is None
        c["right"] += row["right"] is True
        c["wrong"] += row["right"] is False
    refunds = [p for p in payments(events) if p["what"] == REFUND]
    told = [a for e in ruling.values() for a in orders(e)]
    ordered = [a.get("amount_cents") or 0 for a in told if a.get("type") == "REFUND_PAYMENT"]
    why: dict[tuple, list[dict]] = defaultdict(list)  # the refunds risk management stopped, by how and on what rule
    for p in refunds:
        if p["blocked"]:
            why[(p["last"].decision, p["last"].rule)].append(p)
    return {
        "rows": rows,
        "by_category": [{"category": name, **c} for name, c in sorted(cats.items(), key=lambda kv: -kv[1]["filed"])],
        "decided_by": sorted({str(e.attrs["source"]) for e in ruling.values() if e.attrs.get("source")}),
        "model": {"calls": len(calls), "disputes": len({e.dispute_id or e.tx_id for e in calls}),
                  "retried": len({e.dispute_id or e.tx_id for e in calls if (e.attempt or 1) > 1}),
                  "invalid": sum(e.kind == "validation" and e.decision == "invalid" for e in events)},
        "remedies": {
            "refunds_ordered": {"n": sum(c > 0 for c in ordered), "amount": round(sum(ordered) / 100, 2)},
            "refunds_sent": _money(refunds),
            "refunds_approved": _money([p for p in refunds if p["approved"]]),
            "refunds_blocked": _money([p for p in refunds if p["blocked"]]),
            "refunds_blocked_by": sorted(({"outcome": {"reject": "rejected", "hold": "still on hold"}.get(dec, dec),
                                           "rule": rule, **_money(rows),
                                           "reason": Counter(p["last"].reason for p in rows).most_common(1)[0][0]}
                                          for (dec, rule), rows in why.items()), key=lambda x: -x["amount"]),
            "unfreezes_ordered": sum(a.get("type") == "UNFREEZE_ACCOUNT" for a in told),
            # Every remedy ordered, in words: refunds and unfreezes, and the current schema's held-payment orders.
            "orders": dict(Counter(ORDERS.get(a.get("type"), a.get("type")) for a in told).most_common()),
        },
    }


def together(events: list[Event], r: dict, d: dict, h: dict) -> dict:
    """The hand-offs between the three agents, from risk(), disputes() and metrics.headline() of the same events."""
    all_, rem, n = r["totals"]["all"], d["remedies"], h["counts"]
    lanes_of: dict[str, set] = defaultdict(set)
    for e in events:
        if e.tx_id and e.component in LANE:
            lanes_of[e.tx_id].add(LANE[e.component])
    last = metrics.outcomes(events)
    ruled = {e.tx_id: e for e in events if e.kind == "dispute_decision" and e.tx_id}
    t0 = min((e.t_start_ns for e in events if e.pid >= 0), default=0)
    return {
        "handoffs": [
            {"from": LANES[0], "to": LANES[1], "what": "payments submitted", **{k: all_[k] for k in ("n", "amount")}},
            {"from": LANES[1], "to": LANES[0], "what": "payments settled", **all_["approved"]},
            {"from": LANES[1], "to": LANES[0], "what": "payments held or rejected", **all_["blocked"]},
            {"from": LANES[1], "to": LANES[0], "what": "accounts frozen", "n": n["frozen_agents"], "amount": None},
            {"from": LANES[0], "to": LANES[2], "what": "disputes filed",
             "n": sum(e.kind == "dispute_filed" for e in events), "amount": None},
            {"from": LANES[2], "to": LANES[0], "what": "disputes decided", "n": h["disputes"]["decided"],
             "amount": None},
            {"from": LANES[2], "to": LANES[1], "what": "refunds ordered", **rem["refunds_ordered"]},
            {"from": LANES[1], "to": LANES[0], "what": "refunds settled", **rem["refunds_approved"]},
        ],
        "activity": [{"at_ns": e.t_end_ns - t0, "lane": LANE[e.component]}
                     for e in events if e.pid >= 0 and e.component in LANE],
        "journeys": {f"{tx}  (payment {last.get(tx, 'undecided')}, dispute {ruled[tx].decision})": tx
                     for tx, lanes in lanes_of.items() if len(lanes) == 3 and tx in ruled},
    }


def autonomy(events: list[Event], checks: list[Check]) -> dict:
    """Who made each decision, and whether the rules that bound the agents held."""
    who: Counter = Counter()
    decisions = _decisions(events)
    for e in events:
        by_reviewer = e.attrs.get("reason_code") in REVIEWER_CODES
        if e.kind == "tx_decision":
            if by_reviewer:
                who[(REVIEWER, "held payments closed")] += 1
            elif e.attrs.get("event_type") == "risk.resolution":
                who[(LANES[1], "held payments rejected on verified evidence")] += 1
            else:
                who[(LANES[1], "payments decided at the gateway")] += 1
        elif e.kind in ("freeze", "unfreeze"):
            what = "accounts frozen" if e.kind == "freeze" else "accounts released"
            who[(REVIEWER if by_reviewer else LANES[1], what)] += len(e.agents)
        elif e.kind == "dispute_decision":
            who[(LANES[2], "disputes sent to a human" if e.decision == "human_review" else "disputes decided")] += 1
    rows = [{"who": actor, "what": what, "n": n,
             "kind": "reviewer role" if actor == REVIEWER else "escalated" if what.endswith("to a human") else "agent alone"}
            for (actor, what), n in who.items()]

    released = [tx for tx, ds in decisions.items()
                if any(a.decision == "hold" and b.decision == "approve" for a, b in zip(ds, ds[1:]))]
    held = sum(any(d.decision == "hold" for d in ds) for ds in decisions.values())
    enforced = [e for e in events if e.attrs.get("event_type") == "enforcement.decision"]
    rejected = [e for e in enforced if e.decision == "REJECTED"]
    thin = [e.tx_id for e in rejected if len(_data(e).get("verified_patterns") or []) < 2]
    switches = [e for e in events if e.kind in ("freeze", "unfreeze") and e.attrs.get("reason_code")]
    alone = [key(e) for e in switches if e.attrs["reason_code"] not in REVIEWER_CODES]
    kept = {c.name: c for c in checks}
    limits = [
        Check("a held payment is never released", None if not held else not released,
              f"{held} held, {len(released)} later approved" if held else "no payment was held in this run", released),
        Check("the model's advice alone never rejects a payment", None if not enforced else not thin,
              f"{len(rejected)} rejections, each on 2 or more independently verified patterns; "
              f"{len(enforced) - len(rejected)} recommendations left as holds" if enforced and not thin else
              f"{len(thin)} rejections on fewer than 2 verified patterns" if thin else "no investigation in this run", thin),
        Check("only the reviewer role freezes or releases an account", None if not switches else not alone,
              f"{len(switches)} freezes and releases, {len(alone)} by an agent alone" if switches else
              "the log does not say who froze or released accounts in this run", alone),
        *[kept[name] for name in ("no approvals after a freeze", "money conserved",
                                  "one terminal decision per transaction") if name in kept],
    ]
    nodes = [_data(e) for e in events if e.attrs.get("event_type") == "investigation.node"]
    return {
        "who": sorted(rows, key=lambda r: (r["kind"] != "agent alone", r["kind"], -r["n"])),
        "totals": {kind: sum(r["n"] for r in rows if r["kind"] == kind)
                   for kind in ("agent alone", "reviewer role", "escalated")},
        "limits": limits,
        "budget": {"investigations": sum(e.attrs.get("event_type") == "investigation.report" for e in events),
                   "most_model_calls": max((n.get("model_calls") or 0 for n in nodes), default=0),
                   "most_tool_calls": max((n.get("tool_calls") or 0 for n in nodes), default=0),
                   "stopped_by_budget": sum(e.attrs.get("reason_code") == "BUDGET_EXHAUSTED" for e in events)},
    }


def tools(events: list[Event]) -> list[dict]:
    """The models, tools and storage this run reports using, with how often. Only what the log names."""
    end = next((e for e in events if e.kind == "run_end"), None)
    sim = (end.attrs.get("simulator") if end else None) or {}
    out = []
    if (sim.get("llm") or {}).get("response_mode"):
        out.append({"used by": LANES[0], "what": f"agents' model, mode {sim['llm']['response_mode']}",
                    "calls": sim["llm"].get("calls")})
    if sim.get("db"):
        out.append({"used by": "all three", "what": f"database backend: {sim['db']}", "calls": None})
    models = Counter(str(_data(e)["model"]) for e in events
                     if e.attrs.get("event_type") == "investigation.node" and _data(e).get("model"))
    used = Counter(str(_data(e).get("tool")) for e in events if e.attrs.get("event_type") == "investigation.tool")
    asked = Counter(f"{e.component}: {e.request.get('model')}" if isinstance(e.request, dict) and e.request.get("model")
                    else e.component for e in events if e.kind == "llm_call" and LANE.get(e.component) == LANES[2])
    out += [{"used by": LANES[1], "what": f"investigator model: {name}", "calls": n} for name, n in models.items()]
    out += [{"used by": LANES[1], "what": f"investigator tool: {name}", "calls": n} for name, n in used.most_common()]
    out += [{"used by": LANES[2], "what": f"model {name}", "calls": n} for name, n in asked.items()]
    return out


def standins(events: list[Event], r: dict, d: dict) -> list[str]:
    """Which parts of this run the log itself says are stand-ins. Empty when it names none."""
    end = next((e for e in events if e.kind == "run_end"), None)
    mode = (((end.attrs.get("simulator") if end else None) or {}).get("llm") or {}).get("response_mode")
    out = []
    if mode == "mock":
        out.append("the town's agents follow the simulator's rule-based mock policy, not a language model")
    if "mock" in r["investigations"]["models"]:
        out.append("the risk investigator's model is its offline mock")
    if any("stub" in name for name in d["decided_by"]):
        out.append(f"disputes are decided by {', '.join(d['decided_by'])}, the rule-based placeholder")
    return out


def reconcile_payments(r: dict, summary: dict | None) -> Check:
    """risk()'s class-by-path counts against the simulator's summary.json. PENDING until the simulator writes one."""
    name = "payment outcomes match the simulator's summary"
    table = ((summary or {}).get("payments") or {}).get("by_truth_and_outcome")
    if table is None:
        return Check(name, None, "the simulator writes summary.json when the run ends", [])
    off = [f"{what} {path}: this page {r['paths'].get(what, {}).get(path, 0)}, summary {table.get(what, {}).get(path, 0)}"
           for what in sorted(set(table) | set(r["paths"]))
           for path in sorted(set(table.get(what, {})) | set(r["paths"].get(what, {})))
           if r["paths"].get(what, {}).get(path, 0) != table.get(what, {}).get(path, 0)]
    return Check(name, not off, "; ".join(off[:5]), [])
