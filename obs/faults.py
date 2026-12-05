"""Fault injection: deliberate corruption of the event stream, at the emit() boundary.

A check that has never been seen failing proves nothing. Each fault here
breaks the log in one specific way, and tests/test_invariants.py pins which
invariants must go red for it. Because the fault sits inside emit(), it works
on the real pipeline as well as the stand-in one:

    OBS_FAULT=dup_decision python your_runner.py

A fault is a factory returning a function `fields -> list of fields`: return
[] to drop the event, two items to duplicate it. Faults see events before seq
is assigned, so a dropped event leaves no seq gap; only `lose_line` does.
"""

from __future__ import annotations

import itertools
from typing import Callable

Fault = Callable[[dict], list[dict]]


def _nth(kind: str, n: int, change: Callable[[dict], list[dict]], **match: object) -> Callable[[], Fault]:
    """Apply `change` to the n-th event (0-based) of `kind` whose fields equal `match`."""

    def factory() -> Fault:
        counter = itertools.count()

        def fault(f: dict) -> list[dict]:
            hit = f["kind"] == kind and all(f.get(k) == v for k, v in match.items())
            return change(f) if hit and next(counter) == n else [f]

        return fault

    return factory


def _leak(f: dict) -> list[dict]:
    balances = dict(f["attrs"]["balances"])
    first = sorted(balances)[0]
    balances[first] += 100
    return [{**f, "attrs": {**f["attrs"], "balances": balances}}]


FAULTS: dict[str, Callable[[], Fault]] = {
    "drop_received": _nth("tx_received", 4, lambda f: []),
    "dup_decision": _nth("tx_decision", 4, lambda f: [f, dict(f)]),
    "approve_after_freeze": _nth(
        "tx_decision", 0, lambda f: [{**f, "decision": "approve", "rule": None, "reason": "FAULT"}], rule="frozen"
    ),
    "leak_money": _nth("run_end", 0, _leak),
    "phantom_cycle": _nth("cycle_detected", 0, lambda f: [{**f, "agents": ["ghost-1", "ghost-2", "ghost-3"]}]),
    "lose_line": _nth("check", 9, lambda f: [{**f, "_lose": True}]),
}
