"""Helpers for the obs tests: build a log by hand, or by running the stand-in pipeline.

Not a conftest.py on purpose: the pipeline's tests do `from conftest import ...`,
and a second module of that name would shadow theirs. Test files that need the
`clean_run` fixture import it from here.
"""

import itertools

import pytest

from obs import configure, demo
from obs.events import Event, read_events

_seq = itertools.count()


def ev(kind, component="risk", t=0, dur=0, **kw):
    """One hand-built event. `t` and `dur` are nanoseconds."""
    n = next(_seq)
    kw.setdefault("trace_id", kw.get("tx_id") or "trace")
    kw.setdefault("span_id", f"s{n}")
    return Event(seq=n, pid=1, component=component, kind=kind, t_start_ns=t, t_end_ns=t + dur, **kw)


def make_run(path, seed=7, fault=None, n_tx=600, n_rings=6):
    """Run the stand-in pipeline into `path` and return its events."""
    configure(str(path), fault=fault, strict=True)
    demo.run(seed=seed, n_tx=n_tx, n_rings=n_rings)
    return read_events(str(path))


@pytest.fixture(scope="session")
def clean_run(tmp_path_factory):
    """One clean stand-in run, made once however many test files import this."""
    if not _clean:
        path = tmp_path_factory.mktemp("runs") / "clean.jsonl"
        _clean.append((str(path), make_run(path)))
    return _clean[0]


_clean: list = []
