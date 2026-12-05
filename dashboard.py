"""Streamlit dashboard: a pure view over one run log.

    streamlit run dashboard.py

Rules this file keeps:
- It never imports or calls the pipeline. The pipeline is another process that
  appends to runs/*.jsonl; this script only tails the chosen file.
- There is no live mode and no replay mode. Every rerun does `events +=
  tail.poll()` and draws from `events`. A finished file is a tail that reaches
  EOF on the first poll, so a recorded run renders exactly as a live one did.
- No number is computed here. Numbers come from obs.metrics, verdicts from
  obs.invariants, and this file only formats them.
"""

from __future__ import annotations

import glob
import math
import os

import plotly.graph_objects as go
import streamlit as st

import verify
from obs import invariants, metrics, provenance
from obs.events import Event, Tail

RUNS = os.environ.get("OBS_RUNS_DIR", "runs")
STATUS = {True: "PASS", False: "FAIL", None: "PENDING"}

st.set_page_config(page_title="Run observability", layout="wide")
files = sorted(glob.glob(os.path.join(RUNS, "*.jsonl")), key=os.path.getmtime, reverse=True)
if not files:
    st.info(f"No run logs in {RUNS}/ yet. Start the pipeline, or: python -m obs.demo --out {RUNS}/demo.jsonl")
    st.stop()
path = st.sidebar.selectbox("Run log", files)
follow = st.sidebar.toggle("Follow file (1 s)", value=True, help="Turn off while inspecting a trace.")
ss = st.session_state
if ss.get("path") != path:
    ss.path, ss.tail, ss.events, ss.computed = path, Tail(path), [], None


def ms(ns: float | None) -> float | None:
    return None if ns is None else round(ns / 1e6, 3)


def rate(row: list[float] | None, k: int, n: int) -> dict:
    if row is None:
        return {"value": None, "95% low": None, "95% high": None, "k / n": f"{k} / {n}"}
    return {"value": row[0], "95% low": row[1], "95% high": row[2], "k / n": f"{k} / {n}"}


def clip(obj: object, limit: int = 2000) -> object:
    """Display only: a base64 image in a Qwen request would freeze the page. The log keeps it whole."""
    if isinstance(obj, str) and len(obj) > limit:
        return f"{obj[:limit]}... [{len(obj) - limit} more chars in the log]"
    if isinstance(obj, dict):
        return {k: clip(v, limit) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clip(v, limit) for v in obj]
    return obj


def cycle_figure(agents: list[str], edges: list[dict]) -> go.Figure:
    pos = {a: (math.cos(2 * math.pi * i / len(agents)), math.sin(2 * math.pi * i / len(agents)))
           for i, a in enumerate(agents)}
    fig = go.Figure(go.Scatter(
        x=[pos[a][0] for a in agents], y=[pos[a][1] for a in agents], text=agents,
        mode="markers+text", textposition="top center", marker={"size": 26, "color": "#d62728"},
    ))
    for e in edges:
        (x0, y0), (x1, y1) = pos[e["src"]], pos[e["dst"]]
        fig.add_annotation(
            x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
            arrowhead=3, standoff=14, startstandoff=14,
            arrowwidth=3 if e["on_cycle"] else 1, arrowcolor="#d62728" if e["on_cycle"] else "#999999",
        )
    fig.update_layout(height=360, margin={"l": 10, "r": 10, "t": 10, "b": 10}, showlegend=False,
                      xaxis={"visible": False, "range": [-1.4, 1.4]}, yaxis={"visible": False, "range": [-1.4, 1.4]})
    return fig


def render_trace(events: list[Event], tx: str) -> None:
    rows = provenance.trace(events, tx)
    final = next((e for _, e in rows if e.kind == "tx_decision"), None)
    if final:
        st.markdown(f"**{tx}: {final.decision}**. Rule that fired: `{final.rule or 'none'}`. {final.reason or ''}")
    st.dataframe([{
        "event": "· " * depth + e.kind, "component": e.component, "decision": e.decision, "rule": e.rule,
        "reason": e.reason, "attempt": e.attempt, "agents": ", ".join(e.agents) or None,
        "ms": ms(e.t_end_ns - e.t_start_ns), "span_id": e.span_id, "parent_id": e.parent_id,
    } for depth, e in rows], width="stretch")
    for _, e in rows:
        if e.kind == "cycle_detected":
            edges = provenance.cycle_edges(events, e)
            st.markdown(f"**Flagged cycle** ({len(e.agents)} agents, {len(edges)} transactions among them)")
            left, right = st.columns(2)
            left.plotly_chart(cycle_figure(e.agents, edges), key=f"cycle-{e.span_id}")
            right.dataframe(edges, width="stretch")
        elif e.kind == "llm_call":
            title = f"{e.component} call, attempt {e.attempt or 1}, {ms(e.t_end_ns - e.t_start_ns)} ms"
            with st.expander(title, expanded=True):
                left, right = st.columns(2)
                left.caption("raw request")
                left.json(clip(e.request))
                right.caption("raw response")
                right.json(clip(e.response))
        elif e.kind == "validation":
            if e.decision == "valid":
                st.success(f"Validation, attempt {e.attempt or 1}: **valid**")
            else:
                st.warning(f"Validation, attempt {e.attempt or 1}: **invalid** ({e.reason}). Retry follows if allowed.")
    claim = {e.dispute_id: e.truth for _, e in rows if e.kind == "dispute_filed" and e.truth is not None}
    for _, e in rows:  # outcomes last: a parent span sorts before the calls it contains
        if e.kind == "dispute_decision":
            label = {True: " Simulator's label: the claim is true.", False: " Simulator's label: the claim is false.",
                     None: ""}[claim.get(e.dispute_id)]
            st.markdown(f"**Dispute outcome{f' ({e.dispute_id})' if e.dispute_id else ''}: {e.decision}**. "
                        f"{e.reason or ''}{label}")


def matrix(col, title: str, m: dict, truth: tuple[str, str], said: tuple[str, str]) -> None:
    col.subheader(f"Confusion matrix ({title})")
    col.dataframe([{"": f"truth: {truth[0]}", said[0]: m["tp"], said[1]: m["fn"]},
                   {"": f"truth: {truth[1]}", said[0]: m["fp"], said[1]: m["tn"]}], width="stretch")
    col.dataframe([{"rate": "precision", **rate(m["precision"], m["tp"], m["tp"] + m["fp"])},
                   {"rate": "recall", **rate(m["recall"], m["tp"], m["tp"] + m["fn"])},
                   {"rate": "false positive rate", **rate(m["fpr"], m["fp"], m["fp"] + m["tn"])}], width="stretch")


@st.fragment(run_every=1.0 if follow else None)
def view() -> None:
    new = ss.tail.poll()
    ss.events += new
    events = ss.events
    if not events:
        st.info("Waiting for the first event.")
        return
    if new or ss.computed is None:  # an idle file costs nothing: recompute only when the log grew
        done = any(e.kind == "run_end" for e in events)
        h = metrics.headline(events)
        checks = invariants.check_all(events)
        agree = verify.headline(verify.load(path)) == h if done else None
        note = {True: "", False: "verify.py and obs.metrics disagree", None: "compared once the run has ended"}[agree]
        checks.append(invariants.Check("independent recompute agrees (verify.py)", agree, note, []))
        ss.computed = (done, h, checks)
    done, h, checks = ss.computed
    failed = [c.name for c in checks if c.ok is False]
    pending = [c.name for c in checks if c.ok is None]

    st.caption(f"{path} | {len(events)} events | {'complete' if done else 'running'}")
    if failed:
        st.error(f"{len(failed)} of {len(checks)} checks FAIL: " + "; ".join(failed))
    elif pending:
        st.warning(f"{len(checks) - len(pending)} of {len(checks)} checks pass. Pending: " + "; ".join(pending))
    else:
        st.success(f"All {len(checks)} checks pass")
    st.dataframe([{"check": c.name, "status": STATUS[c.ok], "detail": c.detail} for c in checks], width="stretch")

    c, n, t = h["confusion"], h["counts"], h["ttd"]
    tiles = ["sent", "approved", "rejected", "held", "frozen_agents"]
    for col, key in zip(st.columns(len(tiles)), tiles):
        col.metric(key.replace("_", " "), n[key])
    left, right = st.columns(2)
    if not n["labelled"]:
        st.caption("No transaction in this log carries a ground-truth label, so every agent counts as clean "
                   "and these rates say nothing yet.")
    matrix(left, "agents", c, ("fraud", "clean"), ("frozen", "not frozen"))
    matrix(right, "payments", h["confusion_tx"], ("fraud", "clean"), ("held or rejected", "approved"))
    d = h["disputes"]
    if d["decided"] or d["undecided"]:
        left, right = st.columns(2)
        matrix(left, "disputes", h["confusion_disputes"], ("claim true", "claim false"), ("upheld", "denied"))
        right.subheader("Dispute outcomes")
        right.dataframe([{"disputes": name.replace("_", " "), "count": d[name]} for name in d], width="stretch")
        right.caption("The matrix holds disputes that carry a ground-truth label and were upheld or denied. "
                      "Human review and undecided disputes are counted here and left out of it."
                      + ("" if d["labelled"] else " No dispute in this log carries a label, so the matrix is empty."))
    left, right = st.columns(2)
    left.subheader("Time to detect")
    left.markdown(f"**{t['detected']} of {t['rings']}** rings detected. Median **{t['tx_median']}** hops, max "
                  f"{t['tx_max']}. Median **{ms(t['ns_median'])} ms**, max {ms(t['ns_max'])} ms.")
    left.dataframe([{"ring": r["ring_id"], "hops sent": r["hops"], "detected at hop": r["tx"],
                     "ms": ms(r["ns"]), "by": r["detected_by"]} for r in metrics.ttd_rows(events)], width="stretch")
    right.subheader("Latency, self time (ms)")
    right.dataframe([{"component": name, "n": r["n"], "p50": ms(r["p50"]), "p95": ms(r["p95"]), "p99": ms(r["p99"])}
                     for name, r in h["latency_ns"].items()], width="stretch")

    st.subheader("Provenance")
    groups = provenance.groups(events, checks)
    if not groups:
        return
    a, b = st.columns(2)
    group = a.selectbox("Show", list(groups), key="group")
    label = b.selectbox("Transaction or frozen agent", list(groups[group]), key="pick")
    render_trace(events, groups[group][label])


view()
