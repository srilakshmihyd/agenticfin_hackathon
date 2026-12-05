"""Stand-in pipeline: a tiny simulator, risk agent and dispute agent that emit real events.

This is NOT the product. It exists so the dashboard, metrics, invariants,
fault injection and seeded replay can be built and proven before the three
real files call emit(), and it doubles as the worked example of how to call
emit() and span(). Delete it from the demo path once the real pipeline logs.

Deliberately imperfect, so the confusion matrix has something to show: the
cycle detector only sees cycles of 3 or 4 agents with near-equal amounts in a
sliding window, so 5-agent rings are missed (false negatives) and lookalike
normal traffic is occasionally flagged (false positives).

Everything random comes from one random.Random(seed): same seed, same
decisions. Timings differ run to run; decisions must not.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import time

import networkx as nx

from obs import configure, emit, span

LIMIT, WINDOW, MAX_CYCLE = 500, 150, 4


def run(seed: int = 7, n_agents: int = 100, n_tx: int = 2000, n_rings: int = 8,
        dispute_every: int = 40, qwen_ms: float = 0.0, delay_ms: float = 0.0) -> None:
    rng = random.Random(seed)
    agents = [f"a{i:04d}" for i in range(n_agents)]
    bal = {a: rng.randrange(1000, 5000) for a in agents}
    frozen: set[str] = set()
    recent: collections.deque = collections.deque(maxlen=WINDOW)

    plan = [(*rng.sample(agents, 2), rng.randrange(1, 600), False, None) for _ in range(n_tx)]
    for r in range(n_rings):
        k = rng.choice((3, 4, 5))
        ring, amount = rng.sample(agents, k), rng.randrange(100, 400)
        hops = [(ring[i % k], ring[(i + 1) % k], amount, True, f"ring{r}") for i in range(2 * k)]
        start = rng.randrange(len(plan) - 60)
        slots = sorted(rng.sample(range(start, start + 60), len(hops)))
        for slot, hop in reversed(list(zip(slots, hops))):  # back to front keeps hop order
            plan.insert(slot, hop)

    def find_cycle(src: str, dst: str, amount: int) -> list[str] | None:
        g = nx.DiGraph((s, d) for s, d, a in recent if abs(a - amount) * 20 <= amount)
        try:
            path = nx.shortest_path(g, dst, src)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        return [src, *path[:-1]] if 3 <= len(path) <= MAX_CYCLE else None

    def risk(tx: str, src: str, dst: str, amount: int) -> None:
        emit("risk", "tx_received", tx_id=tx)
        with span("risk", "tx_decision", tx_id=tx, src=src, dst=dst, amount=amount) as d:
            fired = None
            for rule, bad, why in (
                ("frozen", src in frozen or dst in frozen, "a party to this transaction is frozen"),
                ("balance", bal[src] < amount, f"balance {bal[src]} < amount {amount}"),
                ("limit", amount > LIMIT, f"amount {amount} > limit {LIMIT}"),
            ):
                emit("risk", "check", rule=rule, decision="fail" if bad else "pass", reason=why if bad else None)
                if bad:
                    fired = (rule, why)
                    break
            if fired is None:
                with span("graph", "check", rule="cycle") as c:
                    cycle = find_cycle(src, dst, amount)
                    c["decision"] = "fail" if cycle else "pass"
                    if cycle:
                        emit("graph", "cycle_detected", agents=cycle, amount=amount)
                if cycle:
                    fired = ("cycle", f"closes a {len(cycle)}-agent cycle of ~{amount}")
                    for a in cycle:
                        frozen.add(a)
                        emit("risk", "freeze", agents=[a], rule="cycle", reason=fired[1])
            recent.append((src, dst, amount))
            if fired:
                d.update(decision="reject", rule=fired[0], reason=fired[1])
            else:
                bal[src] -= amount
                bal[dst] += amount
                d.update(decision="approve", reason="all checks passed")

    def dispute(tx: str, amount: int) -> None:
        with span("dispute", "dispute_decision", tx_id=tx) as d:
            for attempt in (1, 2):
                request = {"model": "qwen-vl-max", "messages": [{"role": "user", "content": [
                    {"type": "text", "text": f"Read the receipt for {tx}. Reply as JSON: tx_id, amount."},
                    {"type": "image_url", "image_url": {"url": f"file://receipts/{tx}.png"}},
                ]}]}
                with span("qwen", "llm_call", attempt=attempt, request=request) as q:
                    time.sleep(qwen_ms / 1000)
                    said = amount if rng.random() > 0.35 else amount + 1  # stand-in for a misread receipt
                    q["response"] = {"choices": [{"message": {"role": "assistant", "content": json.dumps(
                        {"tx_id": tx, "amount": said})}}]}
                ok = said == amount
                emit("dispute", "validation", attempt=attempt, decision="valid" if ok else "invalid",
                     reason=None if ok else f"model said amount {said}, record says {amount}")
                if ok:
                    break
            d.update(decision="approve_dispute" if ok else "human_review",
                     reason=f"validated on attempt {attempt}" if ok else "model output failed validation twice")

    emit("simulator", "run_start", attrs={"seed": seed, "n_agents": n_agents, "balances": dict(bal)})
    for i, (src, dst, amount, truth, ring_id) in enumerate(plan):
        tx = f"tx{i:06d}"
        emit("simulator", "tx_sent", tx_id=tx, src=src, dst=dst, amount=amount, truth=truth, ring_id=ring_id)
        risk(tx, src, dst, amount)
        if i % dispute_every == 0:
            dispute(tx, amount)
        time.sleep(delay_ms / 1000)
    emit("simulator", "run_end", attrs={"balances": dict(bal), "sent": len(plan)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--agents", type=int, default=100)
    p.add_argument("--tx", type=int, default=2000)
    p.add_argument("--rings", type=int, default=8)
    p.add_argument("--fault", default=None)
    p.add_argument("--qwen-ms", type=float, default=20.0)
    p.add_argument("--delay-ms", type=float, default=0.0)
    a = p.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists. One file is one run: pick a new --out.")
    configure(a.out, fault=a.fault)
    run(a.seed, a.agents, a.tx, a.rings, qwen_ms=a.qwen_ms, delay_ms=a.delay_ms)
    print(a.out)
