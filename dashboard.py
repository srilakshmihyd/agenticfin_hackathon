"""Streamlit dashboard: the safety layer between agents that pay each other, over one run.

    streamlit run dashboard.py

The product is the layer: risk management decides a payment before any money
moves, and the dispute agent rules on it afterwards. The town simulator is the
test bed that supplies the agents on both sides of every payment.

Pages (the bar at the top; ?page=together|town|risk|disputes|debug opens one directly):
- Safety layer: all three together. What passed through the layer and what it
  stopped, which decisions an agent made alone, the limits that bound them,
  and one payment followed through all three. This is the page that opens.
- Town simulator: who the agents are, what they do, and what the simulator
  knows to be true. Read from the simulator's own log, runs/<run>/sim_events.jsonl.
- Risk management: what happened to every payment, in dollars, and why.
- Dispute agent: what was claimed, what was decided, and what the decisions
  set in motion.
- Debug: the operator's view from obs.debug (?debug=1 still opens it).

Rules this file keeps:
- It never imports or calls the pipeline. The pipeline is another process that
  appends to runs/*.jsonl; this script only tails the chosen file, and for the
  town page the simulator's log beside it.
- There is no live mode and no replay mode. Every rerun does `events +=
  tail.poll()` and draws from `events`. A finished file is a tail that reaches
  EOF on the first poll, so a recorded run renders exactly as a live one did.
- No number is computed here. Numbers come from obs.metrics, obs.agents and
  obs.town, verdicts from obs.invariants, and this file only formats them.
- A stand-in is named on the page that shows it (obs.agents.standins), so a
  mock policy or a placeholder resolver is never mistaken for the real agent.

The debug page keeps the rules above with two stated exceptions, both about
"is the pipeline alive right now", which the log cannot answer: it compares
the log file's modification time with the wall clock, and it prints the last
lines of <run>.log, the pipeline's own output as scripts/render_start.sh
captured it.
"""

from __future__ import annotations

import glob
import math
import os
import time
from datetime import datetime

# Not used by name. Streamlit imports pandas lazily, on the first table a session
# draws, and that takes seconds on a small host. Plotly meanwhile looks pandas up
# in sys.modules on every figure, so a second session drawing a chart during that
# import got the half-built module and died on pd.Series. Importing it here makes
# every script run wait on the import lock until pandas is whole.
import pandas  # noqa: F401
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import verify
from obs import agents, debug, invariants, metrics, provenance, town
from obs.events import Event, Tail

RUNS = os.environ.get("OBS_RUNS_DIR", "runs")
STALL_S = float(os.environ.get("OBS_STALL_S", "60"))  # a live run's agents can think for half a minute
FOLLOW_S = float(os.environ.get("OBS_FOLLOW_S", "1"))  # how often an open tab asks whether the log grew
STATUS = {True: "PASS", False: "FAIL", None: "PENDING"}
LIMIT = {True: "HELD", False: "BROKEN", None: "not judged yet"}
LOST = {"not received", "undecided", "dispute undecided"}  # flow stages nothing should end in

st.set_page_config(page_title="AgentCircuit: the safety layer between agents", layout="wide")


def show_output(out: str, expanded: bool) -> None:
    """The last lines a run's processes printed, verbatim, as scripts/render_start.sh captured them."""
    try:
        with open(out, "rb") as fh:
            fh.seek(max(0, os.path.getsize(out) - 8000))
            lines = fh.read().decode("utf-8", "replace").splitlines()[-40:]
    except OSError:
        st.caption(f"No process output for this run: {out} does not exist. scripts/render_start.sh writes it.")
        return
    text = "\n".join(lines)
    with st.expander(f"Process output (last {len(lines)} lines of {out})", expanded=expanded or "Traceback" in text):
        st.code(text or "(empty)", language=None)


def show_silent_runs() -> None:
    """Runs that printed something and logged nothing: they are in no run log, so nothing else can show them."""
    silent = [out for out in sorted(glob.glob(os.path.join(RUNS, "*.log")), key=os.path.getmtime, reverse=True)
              if not glob.glob(out.removesuffix(".log") + "*.jsonl") and time.time() - os.path.getmtime(out) > 5]
    if silent:
        st.error(f"{len(silent)} run(s) started and never logged an event, newest first: " + ", ".join(silent[:5]))
        show_output(silent[0], expanded=True)


files = sorted(glob.glob(os.path.join(RUNS, "*.jsonl")), key=os.path.getmtime, reverse=True)
if not files:
    st.info(f"No run logs in {RUNS}/ yet. Start the pipeline, or: python -m obs.demo --out {RUNS}/demo.jsonl")
    show_silent_runs()
    st.stop()
shown = st.session_state.get("path")  # stay on the run being shown when the pipeline starts a newer one
path = st.sidebar.selectbox("Run log", files, index=files.index(shown) if shown in files else 0)
follow = st.sidebar.toggle(f"Follow file ({FOLLOW_S:g} s)", value=True, help="Turn off while inspecting a trace.")
dark = getattr(st.context.theme, "type", None) == "dark"
BLUE, ORANGE, AQUA = ("#338ced", "#e76624", "#00a888") if dark else ("#257de0", "#f47230", "#00b894")
GRAY, CRITICAL, INK = "#9c9c9c", "#dc3c3d", "#efefef" if dark else "#191919"
SIM_DIR = town.run_dir(path)
ss = st.session_state
if ss.get("path") != path:
    ss.path, ss.tail, ss.events, ss.computed = path, Tail(path), [], None
    ss.sim_tail, ss.sim_rows = town.RawTail(os.path.join(SIM_DIR, "sim_events.jsonl")), []


def ms(ns: float | None) -> float | None:
    return None if ns is None else round(ns / 1e6, 3)


def sec(ns: float | None) -> float | None:
    return None if ns is None else round(ns / 1e9, 1)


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


def waterfall(rows: list[tuple[int, Event]]) -> go.Figure:
    """One row per event of a trace, on a shared time axis: a bar for a timed span, a dot for a moment."""
    t0 = min(e.t_start_ns for _, e in rows)
    names = [f"{i + 1}. {'· ' * depth}{e.component}: {debug.label(e)}" for i, (depth, e) in enumerate(rows)]
    timed = [(n, e) for n, (_, e) in zip(names, rows) if e.t_end_ns > e.t_start_ns]
    moments = [(n, e) for n, (_, e) in zip(names, rows) if e.t_end_ns == e.t_start_ns]
    fig = go.Figure([
        go.Bar(name="timed span", orientation="h", y=[n for n, _ in timed], marker={"color": BLUE},
               base=[ms(e.t_start_ns - t0) for _, e in timed], x=[ms(e.t_end_ns - e.t_start_ns) for _, e in timed],
               text=[f"{ms(e.t_end_ns - e.t_start_ns)} ms" for _, e in timed], textposition="outside",
               hovertemplate="%{y}<br>starts at %{base} ms, takes %{x} ms<extra></extra>"),
        go.Scatter(name="moment", mode="markers", y=[n for n, _ in moments], marker={"color": BLUE, "size": 9},
                   x=[ms(e.t_start_ns - t0) for _, e in moments], hovertemplate="%{y}<br>at %{x} ms<extra></extra>"),
    ])
    fig.update_layout(height=90 + 26 * len(rows), margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      legend={"orientation": "h", "y": 1.0, "yanchor": "bottom"},
                      xaxis={"title": "ms since the first event of this trace"},
                      yaxis={"categoryorder": "array", "categoryarray": names[::-1], "automargin": True})
    return fig


def flow_figure(links: list[dict], done: bool) -> go.Figure:
    """The flow links as a Sankey. A node's label carries its count, so nothing depends on colour or hover.
    A payment with no decision is only lost once the run has ended; until then it is in flight."""
    lost = LOST if done else {"not received"}
    size: dict[str, int] = {}
    for side in ("from", "to"):
        totals: dict[str, int] = {}
        for link in links:
            totals[link[side]] = totals.get(link[side], 0) + link["n"]
        size = {name: max(n, size.get(name, 0)) for name, n in {**size, **totals}.items()}
    names = list(size)
    fig = go.Figure(go.Sankey(
        node={"label": [f"{name}: {size[name]}" for name in names], "pad": 18, "thickness": 14,
              "color": [CRITICAL if name in lost else GRAY for name in names], "line": {"width": 0}},
        link={"source": [names.index(link["from"]) for link in links],
              "target": [names.index(link["to"]) for link in links], "value": [link["n"] for link in links],
              "color": ["rgba(220,60,61,0.35)" if link["to"] in lost else "rgba(156,156,156,0.3)" for link in links]},
    ))
    fig.update_layout(height=340, margin={"l": 10, "r": 10, "t": 10, "b": 10})
    return fig


def activity_figure(rows: list[dict], problems: list[dict]) -> go.Figure:
    bad = [p for p in problems if p["at_ns"] is not None]
    fig = go.Figure([
        go.Histogram(name="events logged", x=[sec(r["at_ns"]) for r in rows], nbinsx=60, marker={"color": BLUE},
                     hovertemplate="%{y} events around %{x} s<extra></extra>"),
        go.Scatter(name="problem", mode="markers", x=[sec(p["at_ns"]) for p in bad], y=[0] * len(bad),
                   marker={"color": CRITICAL, "symbol": "x", "size": 10}, cliponaxis=False,
                   text=[f"{p['component']}: {p['what']}" for p in bad], hovertemplate="%{text}<br>%{x} s<extra></extra>"),
    ])
    fig.update_layout(height=260, margin={"l": 10, "r": 10, "t": 10, "b": 10}, bargap=0.1,
                      legend={"orientation": "h", "y": 1.0, "yanchor": "bottom"},
                      xaxis={"title": "seconds since the first event"}, yaxis={"title": "events"})
    return fig


def debug_view(events: list[Event], done: bool, h: dict, checks: list) -> None:
    r = debug.report(events, checks)
    errors = [p for p in r["problems"] if p["level"] == "error"]
    idle = time.time() - os.path.getmtime(path)
    stalled = not done and idle > STALL_S
    st.caption(f"{path} | {len(events)} events over {sec(r['span_ns'])} s | "
               f"{'complete' if done else 'STALLED' if stalled else 'running'} | log last written {idle:.0f} s ago")
    if stalled:
        st.error(f"No new event for {idle:.0f} s and the run has not ended. Either the pipeline died or it is "
                 "waiting on a model call: the process output and the last events below say which.")

    st.subheader(f"Problems: {len(errors)} errors, {len(r['problems']) - len(errors)} warnings")
    if r["problems"]:
        st.dataframe([{"level": p["level"].upper(), "at (s)": sec(p["at_ns"]), "component": p["component"],
                       "what": p["what"], "detail": p["detail"], "id": p["key"]} for p in r["problems"]],
                     width="stretch")
    else:
        st.success("Nothing in this log reports a problem.")
    show_output(path.removesuffix(".jsonl").removesuffix(".obs") + ".log",
                expanded=stalled or any("simulator's summary" in p["what"] for p in errors))
    show_silent_runs()

    st.subheader("Flow")
    left, right = st.columns(2)
    if r["flow"]:
        left.plotly_chart(flow_figure(r["flow"], done), key="flow")
    left.caption("Every payment sent is on one path. Red is a stage nothing should end in"
                 + ("." if done else "; a payment still undecided is in flight until the run ends."))
    right.markdown(f"**In flight: {len(r['in_flight'])}** (waiting for the next stage, longest wait first)")
    right.dataframe([{"id": w["id"], "stage": w["stage"], "waiting on": w["waiting_on"],
                      "waiting (s)": sec(w["waiting_ns"]), "since (s)": sec(w["since_ns"])} for w in r["in_flight"]],
                    width="stretch")

    st.subheader("Latency")
    left, right = st.columns(2)
    left.markdown("**Hand-offs (ms)**")
    left.dataframe([{"stage": name, "n": s["n"], "p50": ms(s["p50"]), "p95": ms(s["p95"]), "max": ms(s["max"])}
                    for name, s in r["stages"].items()], width="stretch")
    left.markdown("**Self time by component (ms)**")
    left.dataframe([{"component": name, "n": s["n"], "p50": ms(s["p50"]), "p95": ms(s["p95"]), "p99": ms(s["p99"])}
                    for name, s in h["latency_ns"].items()], width="stretch")
    right.markdown("**Slowest spans (ms, whole duration)**")
    right.dataframe([{"ms": ms(s["ns"]), "component": s["component"], "what": s["what"], "id": s["id"],
                      "at (s)": sec(s["at_ns"])} for s in r["slowest"]], width="stretch")
    st.markdown("**Longest silences**: time in which no component logged anything, such as the simulator "
                "waiting on its agents' model calls, which are not in the shared log.")
    st.dataframe([{"silence (ms)": ms(g["ns"]), "starts at (s)": sec(g["at_ns"]), "last event before": g["after"],
                   "first event after": g["before"]} for g in r["silences"]], width="stretch")
    st.plotly_chart(activity_figure(debug.activity(events), r["problems"]), key="activity")

    st.subheader("Trace")
    picks = {
        "Problems": {f"{p['what']}  [{p['key']}]": p["key"] for p in r["problems"] if p["key"]},
        "In flight": {f"{w['id']}  ({w['stage']})": w["key"] for w in r["in_flight"]},
        "Slowest spans": {f"{ms(s['ns'])} ms  {s['what']}  [{s['key']}]": s["key"] for s in r["slowest"]},
        **provenance.groups(events, checks),
    }
    picks = {name: items for name, items in picks.items() if items}
    if not picks:
        return
    a, b = st.columns(2)
    group = a.selectbox("Show", list(picks), key="debug_group")
    label = b.selectbox("Trace", list(picks[group]), key="debug_pick")
    rows = provenance.trace(events, picks[group][label])
    if rows:
        st.plotly_chart(waterfall(rows), key="waterfall")
    render_trace(events, picks[group][label])


def render_trace(events: list[Event], tx: str) -> None:
    rows = provenance.trace(events, tx)
    final = next((e for _, e in rows if e.kind == "tx_decision"), None)
    if final:  # in a dispute's trace this is the payment the dispute is about, not the dispute's outcome
        what = "The disputed payment, " if any(e.kind == "dispute_decision" for _, e in rows) else ""
        st.markdown(f"**{what}{tx}: {final.decision}**. Rule that fired: `{final.rule or 'none'}`. {final.reason or ''}")
    st.dataframe([{
        "event": "· " * depth + e.kind, "agent": agents.LANE.get(e.component), "component": e.component,
        "decision": e.decision, "rule": e.rule,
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
            notes = agents.followed(e)  # what the decision set in motion, verbatim
            st.markdown(f"**Dispute outcome{f' ({e.dispute_id})' if e.dispute_id else ''}: {e.decision}**. "
                        f"{e.reason or ''}{'.' if e.reason and not e.reason.endswith('.') else ''}{label}"
                        + (f" What followed: {'; '.join(map(str, notes))}." if notes else ""))


def matrix(col, title: str, m: dict, truth: tuple[str, str], said: tuple[str, str]) -> None:
    col.subheader(f"Confusion matrix ({title})")
    col.dataframe([{"": f"truth: {truth[0]}", said[0]: m["tp"], said[1]: m["fn"]},
                   {"": f"truth: {truth[1]}", said[0]: m["fp"], said[1]: m["tn"]}], width="stretch")
    col.dataframe([{"rate": "precision", **rate(m["precision"], m["tp"], m["tp"] + m["fp"])},
                   {"rate": "recall", **rate(m["recall"], m["tp"], m["tp"] + m["fn"])},
                   {"rate": "false positive rate", **rate(m["fpr"], m["fp"], m["fp"] + m["tn"])}], width="stretch")


def usd(x: float | None) -> str:
    return "n/a" if x is None else f"${x:,.0f}"


def plain(word: str | None) -> str | None:
    """A simulator code as words, e.g. payment_falsely_flagged as payment falsely flagged."""
    return word.replace("_", " ") if word else word


def blocked_split(total: dict) -> str:
    """How many of the blocked payments are final. A hold moves no money but is not a decision yet."""
    return f"Of those, {total['rejected']['n']} rejected and {total['held']['n']} still on hold." \
        if total["blocked"]["n"] else ""


def clock(t: str | None) -> str:
    """A simulator timestamp as town time, e.g. Thu 08:29."""
    return datetime.fromisoformat(t).strftime("%a %H:%M") if t else "n/a"


def plain(name: str | None) -> str:
    """A simulator identifier in words: laundering:fan_in becomes "laundering: fan in"."""
    return (name or "").replace(":", ": ").replace("_", " ")


def cents(c: int | None) -> float | None:
    return None if c is None else c / 100


# Role is identity across a scatter of points, where only three hues stay distinct for every reader. So the
# three criminal roles with one or two agents share a hue and differ by marker shape; the name is beside each.
ROLE_STYLE = {"honest": (BLUE, "circle"), "mule": (AQUA, "circle"), "front": (ORANGE, "square"),
              "scammer": (ORANGE, "diamond"), "thief": (ORANGE, "triangle-up")}


def network_figure(roster: list[dict], edges: list[dict], outside: list[dict]) -> go.Figure:
    """Who paid whom. Residents sit on a circle in roster order, so the honest ones are together and the criminals
    are together, turned to the right-hand side where each name fits beside its marker. An account outside the town
    (cash brought in) sits outside the circle, next to whoever it paid. One line per pair of accounts, whichever
    way the money went; hover its middle for both directions."""
    bad = sum(a["role"] != "honest" for a in roster)
    turn = len(roster) - bad + (bad - 1) / 2 if bad else 0  # the middle criminal lands at angle 0
    angles = {a["agent"]: 2 * math.pi * (i - turn) / len(roster) for i, a in enumerate(roster)}
    pos = {name: (math.cos(angle), math.sin(angle)) for name, angle in angles.items()}
    for k, a in enumerate(outside):
        near = [pos[p] for e in edges for p in (e["src"], e["dst"]) if a["agent"] in (e["src"], e["dst"]) and p in pos]
        angle = math.atan2(sum(y for _, y in near), sum(x for x, _ in near)) if near else 0.0
        angle += 0.25 * k  # a second outside account would not land on the first
        pos[a["agent"]] = (1.42 * math.cos(angle), 1.42 * math.sin(angle))
    pairs: dict[tuple, dict] = {}
    for e in edges:
        if e["src"] in pos and e["dst"] in pos:
            p = pairs.setdefault(tuple(sorted((e["src"], e["dst"]))), {"fraud": 0, "lines": []})
            p["fraud"] += e["fraud"]
            p["lines"].append(f"{e['src']} → {e['dst']}: {e['n']} payment{'s' * (e['n'] != 1)}, "
                              f"${e['cents'] / 100:,.2f}" + (f" ({e['fraud']} labelled fraud)" if e["fraud"] else ""))
    fig = go.Figure()
    for name, color, width, fraud in (("payments", GRAY, 1, False), ("payments labelled fraud", CRITICAL, 2, True)):
        xs, ys, mx, my, said = [], [], [], [], []
        for (a, b), p in pairs.items():
            if bool(p["fraud"]) == fraud:
                xs += [pos[a][0], pos[b][0], None]
                ys += [pos[a][1], pos[b][1], None]
                mx.append((pos[a][0] + pos[b][0]) / 2)
                my.append((pos[a][1] + pos[b][1]) / 2)
                said.append("<br>".join(p["lines"]))
        fig.add_trace(go.Scatter(name=name, x=xs, y=ys, mode="lines", hoverinfo="skip", opacity=0.9 if fraud else 0.4,
                                 line={"color": color, "width": width}, legendgroup=name))
        fig.add_trace(go.Scatter(x=mx, y=my, mode="markers", marker={"size": 12, "color": "rgba(0,0,0,0)"},
                                 text=said, hovertemplate="%{text}<extra></extra>", showlegend=False, legendgroup=name))
    ring = "#0e1117" if dark else "#ffffff"  # the page behind the chart: a gap where a line meets a marker

    def where(x: float, y: float) -> str:
        return "middle right" if x > 0.2 else "middle left" if x < -0.2 else "top center" if y > 0 else "bottom center"

    groups = [(role or "role not recorded", ROLE_STYLE.get(role, (GRAY, "circle")),
               [a for a in roster if a["role"] == role]) for role in dict.fromkeys(a["role"] for a in roster)]
    if outside:
        groups.append(("money from outside town", (GRAY, "square-open"), outside))
    for name, (color, symbol), rows in groups:
        fig.add_trace(go.Scatter(
            name=name, mode="markers+text", textposition=[where(*pos[a["agent"]]) for a in rows],
            x=[pos[a["agent"]][0] for a in rows], y=[pos[a["agent"]][1] for a in rows],
            text=[a["agent"] for a in rows], textfont={"size": 12},
            marker={"size": 13, "color": color, "symbol": symbol, "line": {"width": 2, "color": ring}},
            customdata=[[name, a["paid_cents"] / 100, a["received_cents"] / 100, a["payments"]] for a in rows],
            hovertemplate="<b>%{text}</b> (%{customdata[0]})<br>%{customdata[3]} payments sent"
                          "<br>paid $%{customdata[1]:,.2f}<br>received $%{customdata[2]:,.2f}<extra></extra>"))
    fig.update_layout(height=480, margin={"l": 10, "r": 10, "t": 10, "b": 10}, hovermode="closest",
                      legend={"orientation": "h", "y": -0.02, "yanchor": "top"},
                      xaxis={"visible": False, "range": [-1.45, 1.9], "fixedrange": True},
                      yaxis={"visible": False, "range": [-1.2, 1.2], "fixedrange": True, "scaleanchor": "x"})
    return fig


def actions_figure(rows: list[dict]) -> go.Figure:
    """Actions by type, most common on top: what the simulator carried out, and what it refused (a job past an
    agent's capacity, a payment from a frozen account). Counts are on the bars and in the hover."""
    names = [plain(r["type"]) for r in rows]
    fig = go.Figure([
        go.Bar(name=name, orientation="h", y=names, x=[pick(r) for r in rows],
               marker={"color": color, "cornerradius": 4, "line": {"width": 1, "color": "rgba(0,0,0,0)"}},
               text=[f"{pick(r):,}" if pick(r) else "" for r in rows], textposition="inside", insidetextanchor="middle",
               hovertemplate="%{y}: %{x:,} " + name + "<extra></extra>")
        for name, pick, color in (("carried out", lambda r: r["n"] - r["failed"], BLUE),
                                  ("refused", lambda r: r["failed"], ORANGE))])
    fig.update_layout(barmode="stack", height=90 + 34 * len(rows), margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "traceorder": "normal"},
                      uniformtext={"minsize": 10, "mode": "hide"}, xaxis={"title": "actions"},
                      yaxis={"categoryorder": "array", "categoryarray": names[::-1]})
    return fig


def outcome_figure(rows: list[dict]) -> go.Figure:
    """Dollars approved against dollars held or rejected, per kind of payment. Colour is the outcome, not a verdict:
    approving is right for a customer's payment and wrong for a fraudulent one, and the row label says which."""
    names = [f"{r['what']} ({r['class']})" if r["class"] and r["what"] != r["class"] else str(r["what"]) for r in rows]
    fig = go.Figure([
        go.Bar(name=name, orientation="h", y=names, x=[r[k]["amount"] for r in rows],
               marker={"color": color, "cornerradius": 4, "line": {"width": 1, "color": "rgba(0,0,0,0)"}},
               text=[f"${r[k]['amount']:,.0f}" if r[k]["amount"] else "" for r in rows], textposition="inside",
               insidetextanchor="middle", customdata=[r[k]["n"] for r in rows],
               hovertemplate="%{y}<br>" + name + ": $%{x:,.2f} in %{customdata} payments<extra></extra>")
        for name, k, color in (("approved and settled", "approved", BLUE), ("held or rejected", "blocked", ORANGE))])
    fig.update_layout(barmode="stack", height=90 + 38 * len(rows), margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "traceorder": "normal"},
                      uniformtext={"minsize": 10, "mode": "hide"}, xaxis={"title": "dollars submitted"},
                      yaxis={"categoryorder": "array", "categoryarray": names[::-1]})
    return fig


def lanes_figure(rows: list[dict]) -> go.Figure:
    """Events logged over time, one row per agent on one shared time axis: the three overlap when they run at once."""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09, subplot_titles=agents.LANES)
    for i, lane in enumerate(agents.LANES, start=1):
        fig.add_trace(go.Histogram(x=[sec(r["at_ns"]) for r in rows if r["lane"] == lane], nbinsx=80, name=lane,
                                   marker={"color": BLUE}, hovertemplate="%{y} events around %{x} s<extra></extra>"),
                      row=i, col=1)
    fig.update_layout(height=380, margin={"l": 10, "r": 10, "t": 30, "b": 10}, showlegend=False, bargap=0.1)
    fig.update_xaxes(title_text="seconds since the first event", row=3, col=1)
    return fig


def layer_figure(handoffs: list[dict]) -> go.Figure:
    """The safety layer drawn where it sits: between the agent that pays and the agent that is paid, with what
    reached it, what it let through and what it stopped. Text is drawn at a fixed size so it reads on a
    projector; the same rows are in the table under it."""
    said = {x["what"]: (f"{x['n']:,} {x['what']}", f"({usd(x['amount'])})" if x["amount"] is not None else "")
            for x in handoffs}

    def words(*names: str, wrap: bool = True) -> str:
        return "<br>".join(("<br>" if wrap else " ").join(part for part in said[n] if part) for n in names if n in said)

    fig = go.Figure()
    fig.add_shape(type="rect", x0=3.4, x1=6.6, y0=0.3, y1=4.6, line={"color": BLUE, "width": 2, "dash": "dot"},
                  fillcolor="rgba(37,125,224,0.06)")
    fig.add_annotation(x=5.0, y=4.32, text="<b>Safety layer</b>", showarrow=False, font={"size": 14})
    for name, x0, x1, y0, y1 in (("Agent<br>that pays", 0.1, 1.5, 0.6, 3.9), ("Agent<br>that is paid", 8.5, 9.9, 0.6, 3.9),
                                 (agents.LANES[1], 3.9, 6.1, 3.0, 3.9), (agents.LANES[2], 3.9, 6.1, 0.6, 1.5)):
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, line={"color": GRAY, "width": 2}, fillcolor="rgba(0,0,0,0)")
        fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=f"<b>{name}</b>", showarrow=False, font={"size": 14})

    def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                           text="", arrowhead=3, arrowwidth=2, arrowcolor=GRAY)

    def label(text: str, x: float, y: float, anchor: str = "bottom") -> None:
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, yanchor=anchor, font={"size": 12}, align="center")

    arrow(1.5, 3.45, 3.9, 3.45)   # payments reach risk management
    label(words("payments submitted"), 2.45, 3.52)
    arrow(6.1, 3.45, 8.5, 3.45)   # what it let through
    label(words("payments settled"), 7.55, 3.52)
    label(words("payments held or rejected", "accounts frozen", wrap=False), 5.0, 2.92, "top")  # what it stopped
    arrow(1.5, 1.25, 3.9, 1.25)   # an agent disputes
    label(words("disputes filed"), 2.45, 1.32)
    arrow(3.9, 0.9, 1.5, 0.9)     # the ruling goes back
    label(words("disputes decided"), 2.45, 0.83, "top")
    arrow(4.3, 1.5, 4.3, 2.22)    # the remedy goes back through risk management
    label(words("refunds ordered"), 5.3, 1.86, "middle")
    arrow(3.4, 2.35, 1.5, 2.35)   # and reaches the agent only if risk management approves it
    label(words("refunds settled"), 2.45, 2.42)
    fig.update_layout(height=400, margin={"l": 0, "r": 0, "t": 0, "b": 0}, showlegend=False,
                      xaxis={"visible": False, "range": [0, 10], "fixedrange": True},
                      yaxis={"visible": False, "range": [0.1, 4.8], "fixedrange": True})
    return fig


def load() -> tuple | None:
    """Poll both logs and recompute only when one of them grew. None until the first event."""
    new = ss.tail.poll()
    ss.events += new
    grew = ss.sim_tail.poll()
    ss.sim_rows += grew
    if not ss.events:
        st.info("Waiting for the first event.")
        return None
    if new or grew or ss.computed is None:  # an idle file costs nothing
        events = ss.events
        done = any(e.kind == "run_end" for e in events)
        h = metrics.headline(events)
        checks = invariants.check_all(events)
        agree = verify.headline(verify.load(path)) == h if done else None
        note = {True: "", False: "verify.py and obs.metrics disagree", None: "compared once the run has ended"}[agree]
        checks.append(invariants.Check("independent recompute agrees (verify.py)", agree, note, []))
        r, d = agents.risk(events), agents.disputes(events)
        sim = town.report(ss.sim_rows) if ss.sim_rows else None
        if sim:  # a run with a simulator directory: its summary.json is a second, independent count
            summary = town.load_summary(SIM_DIR) if done else None
            checks += [agents.reconcile_payments(r, summary), town.reconcile(sim, summary)]
        both = agents.together(events, r, d, h)
        both.update(autonomy=agents.autonomy(events, checks), tools=agents.tools(events))
        ss.computed = (done, h, checks, r, d, both, sim, agents.standins(events, r, d))
    return ss.computed


def top(done: bool, standins: list[str], about: str) -> None:
    st.caption(f"{path} | {len(ss.events)} events | {'complete' if done else 'running'}")
    st.markdown(about)
    if standins:
        st.caption("Stand-ins in this run: " + "; ".join(standins) + ".")


def check_line(checks: list, name: str) -> None:
    c = next((c for c in checks if c.name == name), None)
    if c:
        st.caption(f"Cross-check, {c.name}: {STATUS[c.ok]}{'. ' + c.detail if c.detail else ''}")


def pick_trace(events: list[Event], groups: dict[str, dict[str, str]], prefix: str = "") -> None:
    groups = {name: items for name, items in groups.items() if items}
    if not groups:
        return
    a, b = st.columns(2)
    group = a.selectbox("Show", list(groups), key=f"{prefix}group")
    label = b.selectbox("Payment, dispute or frozen account", list(groups[group]), key=f"{prefix}pick")
    render_trace(events, groups[group][label])


def town_page(done: bool, h: dict, checks: list, r: dict, d: dict, t: dict, sim: dict | None, standins: list) -> None:
    top(done, [s for s in standins if "town" in s],
        "**Town simulator: the agents on both sides of every payment.** Agents with their own trades, needs and "
        "habits buy services from each other and pay through the bank. Each decides when to check its phone and "
        "what to do next. The simulator knows who is honest and labels every payment; the safety layer is never "
        "shown those labels. This is the test bed, not the product.")
    if sim is None:
        st.info(f"This run has no simulator log ({os.path.join(SIM_DIR, 'sim_events.jsonl')}), so there is no town "
                "activity to show. The other pages read the shared event log and work without it.")
        return
    n, run, roster = sim["counts"], sim["run"], sim["roster"]
    dollars = st.column_config.NumberColumn(format="dollar")
    cols = st.columns(6)
    cols[0].metric("residents", n["agents"])
    criminals = sum(a["role"] not in (None, "honest") for a in roster)
    cols[0].caption(f"{n['honest']} honest, {criminals} criminal" if n["honest"] or criminals else "roles not recorded")
    cols[1].metric("check-ins", n["check_ins"])
    cols[1].caption("times an agent looked at its phone and chose what to do")
    cols[2].metric("actions", n["actions"])
    cols[2].caption(f"{n['failed_actions']} refused by the simulator")
    cols[3].metric("payments", n["payments"])
    cols[3].caption(f"${n['moved_cents'] / 100:,.0f} moved: approved when sent")
    cols[4].metric("takeovers", n["compromises"])
    cols[4].caption("injected: an attacker pays out of an honest account")
    cols[5].metric("disputes filed", n["disputes_filed"])
    cols[5].caption(f"{n['disputes_decided']} decided")
    st.caption(f"Town time {clock(run['t_first'])} to {clock(run['t_last'])}. Seed {run['seed']}. "
               + (f"Run ended: {run['stop_reason']}." if run["ended"] else "The run is still going."))

    left, right = st.columns([3, 2], gap="large")
    left.subheader("Who pays whom")
    left.plotly_chart(network_figure(roster, sim["edges"], sim["outside"]), key="network",
                      config={"displayModeBar": False})
    for a in sim["outside"]:
        left.caption(f"The open square, {a['agent']}, is not a resident: it is money brought into town from outside, "
                     f"{a['payments']} payments of which ${a['paid_cents'] / 100:,.0f} moved.")
    right.subheader("What the agents do")
    right.plotly_chart(actions_figure(sim["actions"]), key="actions", config={"displayModeBar": False})
    right.caption("The simulator refuses an action the town's rules do not allow, such as taking a job past an "
                  "agent's capacity or filing the same dispute twice, and tells the agent why.")

    st.subheader("The agents")
    st.dataframe([{"agent": a["agent"], "role": a["role"], "check-ins": a["check_ins"], "actions": a["actions"],
                   "refused": a["failed"], "payments sent": a["payments"], "paid": cents(a["paid_cents"]),
                   "received": cents(a["received_cents"]), "disputes filed": a["disputes"]} for a in roster],
                 width="stretch", hide_index=True, column_config={"paid": dollars, "received": dollars})
    st.caption("The role is the simulator's ground truth; the safety layer never sees it. Paid and received count "
               "money that moved: payments approved when they were sent. A held payment is never released.")

    st.subheader("What the simulator knows about each payment")
    st.dataframe([{"label": x["label"], "what it was": plain(x["scheme"]) or "ordinary trade",
                   "sent by": x["initiated_by"], "payments": x["n"], "dollars": cents(x["cents"])}
                  for x in sim["truth"]], width="stretch", hide_index=True, column_config={"dollars": dollars})
    st.caption("Sent by: the owner is the account holder; crime is the criminals' script; an attacker is an injected "
               "account takeover; the bank is the dispute desk paying a refund. Dollars are what was sent, whether "
               "or not it moved.")

    st.subheader("The crimes the simulator scripted")
    if sim["cases"]:
        st.dataframe([{"operation": c["case_id"], "collector": c["collector"],
                       "town time": f"{clock(c['started'])} to {clock(c['finished']) if c['finished'] else 'now'}",
                       "steps, in order": ", ".join(f"{plain(k)} {v}" for k, v in c["steps"].items()),
                       "payments": c["payments"], "dollars": cents(c["cents"]),
                       "approved": c["decisions"].get("APPROVED", 0),
                       "held or rejected": c["payments"] - c["decisions"].get("APPROVED", 0)} for c in sim["cases"]],
                     width="stretch", hide_index=True, column_config={"dollars": dollars})
        st.caption("Each laundering operation moves dirty money in steps: cash from outside town into mule accounts, "
                   "many accounts paying one collector (fan in), money passed round a loop of mules (cycle), the "
                   "collector paying many accounts (fan out), then purchases from honest residents. Approved and "
                   "held or rejected are as decided when each payment was sent. "
                   + {"obvious": "This run's style is obvious: steps minutes apart, in round amounts.",
                      "subtle": "This run's style is subtle: steps spread over hours."}.get(
                       sim["cases"][-1]["style"], ""))
    if sim["thefts"]:
        st.caption("Thefts at night, sold on in town as stolen goods: " + "; ".join(
            f"{x['thief']} took {x['items']} from {x['victim']} ({clock(x['t'])})" for x in sim["thefts"]) + ".")
    if not sim["cases"] and not sim["thefts"]:
        st.caption("The simulator scripted no laundering operation or theft in this run. The fraud in the table "
                   "above came from the agents' own payments and from injected account takeovers." if done else
                   "No laundering operation or theft has happened in this run yet.")

    st.subheader("Latest activity, in the agents' own words")
    to = {"offer_service": "town board", "dispute": "dispute desk"}

    def decision_first(result: str) -> str:
        """The simulator writes "pay-7cb4... $25.00 to felix: HELD (elevated risk)", and a narrow column cuts it before
        the decision. Same words, decision first. A duplicate fault reports two payments, joined by "; "."""
        def one(part: str) -> str:
            head, colon, decision = part.partition(": ")
            payment, _, what = head.partition(" ")
            return f"{decision}: {what}, {payment}" if colon and payment.startswith("pay-") else part
        return "; ".join(one(part) for part in result.split("; "))

    st.dataframe([{"town time": clock(f["t"]), "agent": f["agent"], "action": plain(f["type"]),
                   "to": f["target"] or to.get(f["type"], ""),
                   "amount": "" if f["amount_cents"] is None else f"${f['amount_cents'] / 100:,.2f}",
                   "result": decision_first(f["result"]) if f["ok"] else f"refused: {f['result']}",
                   "what they wrote": f["words"] or ""}
                  for f in sim["feed"]], width="stretch", hide_index=True,
                 column_config={"result": st.column_config.TextColumn(width=260),  # long text: click a cell for all
                                "what they wrote": st.column_config.TextColumn(width=300)})
    st.caption(f"The newest {len(sim['feed'])} actions, newest first. The laundering ring's payments are scripted, "
               "not chosen, so they are in the crimes table and not here.")
    check_line(checks, "town activity matches the simulator's summary")


def risk_page(done: bool, h: dict, checks: list, r: dict, d: dict, t: dict, sim: dict | None, standins: list) -> None:
    top(done, [s for s in standins if "risk" in s],
        "**Risk management: the layer before money moves.** Every payment one agent sends another goes through one "
        "gateway. Policy checks come first, then graph detectors score it. Low risk is approved and the money "
        "moves. Elevated risk is held with no money moved, and an investigator looks at it. A hold can be "
        "rejected; it is never released.")
    totals, n = r["totals"], h["counts"]
    fraud, cust, refunds, every = totals["fraud"], totals["customers"], totals["refunds"], totals["all"]
    # Every tile is dollars; the count of payments behind it is in its caption.
    cols = st.columns(5)
    cols[0].metric("sent through the layer", usd(every["amount"]))
    cols[0].caption(f"{every['n']} payments")
    cols[1].metric("fraud stopped", usd(fraud["blocked"]["amount"]))
    cols[1].caption(f"{fraud['blocked']['n']} of {fraud['n']} payments labelled fraud, {usd(fraud['amount'])} in all. "
                    + blocked_split(fraud))
    cols[2].metric("fraud let through", usd(fraud["approved"]["amount"]))
    cols[2].caption(f"{fraud['approved']['n']} of {fraud['n']} payments labelled fraud")
    cols[3].metric("customers' payments blocked", usd(cust["blocked"]["amount"]))
    cols[3].caption(f"{cust['blocked']['n']} of {cust['n']} legitimate payments, {usd(cust['amount'])} in all. "
                    + blocked_split(cust))
    cols[4].metric("refunds blocked", usd(refunds["blocked"]["amount"]))
    if refunds["n"]:
        cols[4].caption(f"{refunds['blocked']['n']} of {refunds['n']} refunds the dispute agent ordered, "
                        f"{usd(refunds['amount'])} in all. " + blocked_split(refunds))
    else:
        cols[4].caption("The dispute agent ordered no refund in this log.")
    if refunds["blocked"]["n"]:
        st.warning(f"Risk management blocked {refunds['blocked']['n']} of the {refunds['n']} refunds the dispute "
                   "agent ordered: one agent decided money should go back, and the other stopped it.")
    if not n["labelled"]:
        st.caption("No payment in this log carries a ground-truth label, so the fraud and customer figures are empty.")

    st.subheader("What happened to the money, by what each payment really was")
    if r["by_truth"]:
        st.plotly_chart(outcome_figure(r["by_truth"]), key="outcome")
    st.caption("The class and scheme are the simulator's labels. Blocked means held or rejected: no money moved. "
               "Approving nothing would stop every fraud dollar and block every customer; approving everything "
               "would do the opposite.")
    with st.expander("The same figures, as a table"):
        st.dataframe([{"class": x["class"], "what": x["what"], "payments": x["n"], "dollars": x["amount"],
                       "approved": x["approved"]["n"], "approved ($)": x["approved"]["amount"],
                       "blocked": x["blocked"]["n"], "blocked ($)": x["blocked"]["amount"]}
                      for x in r["by_truth"]], width="stretch")
    check_line(checks, "payment outcomes match the simulator's summary")

    left, right = st.columns(2)
    left.subheader("How each payment was decided")
    left.dataframe([{"path": x["path"], "rule": x["rule"], "payments": x["n"], "dollars": x["amount"],
                     "most common reason": x["reason"]} for x in r["outcomes"]], width="stretch")
    right.subheader("Which detector held it")
    if r["signals"]:
        right.dataframe([{"detector": x["signal"], "payments held": x["fired"], "fraud": x["fraud"], "error": x["error"],
                          "legitimate": x["legit"]} for x in r["signals"]], width="stretch")
        right.caption("Per detector: how many of the payments it held were fraud, a processing error, or legitimate.")
    else:
        right.caption("No decision in this log names a detector signal.")
    i = r["investigations"]
    if i["reports"]:
        said = lambda counts: ", ".join(f"{k}: {v}" for k, v in counts.items())  # noqa: E731
        st.markdown(f"**Investigations.** {i['held']} payments held, {i['reports']} investigated. "
                    f"The investigator recommended {said(i['recommendations'])}. Enforcement decided "
                    f"{said(i['enforcement'])}. Tools called: {said(i['tools'])}. Model: {', '.join(i['models']) or 'not logged'}.")

    st.subheader("Frozen accounts")
    left, right = st.columns(2)
    left.dataframe([{"account": f["agent"], "at (s)": sec(f["at_ns"]), "rule": f["rule"], "reason": f["reason"],
                     "simulator says": {True: "bad actor", False: "honest", None: None}[f["fraud"]],
                     "released later": f["released"]} for f in r["freezes"]], width="stretch")
    ttd = h["ttd"]
    left.caption(f"{ttd['detected']} of {ttd['rings']} fraud schemes led to a freeze"
                 + (f", after a median of {ttd['tx_median']} of their payments." if ttd["detected"] else "."))
    matrix(right, "agents", h["confusion"], ("fraud", "clean"), ("frozen", "not frozen"))
    with st.expander("Payment-level confusion matrix, with 95% intervals"):
        matrix(st, "payments", h["confusion_tx"], ("fraud", "clean"), ("held or rejected", "approved"))

    st.subheader("One payment's decision")
    groups = provenance.groups(ss.events, checks)
    pick_trace(ss.events, {k: v for k, v in groups.items() if k != "Disputes"}, "risk_")


def dispute_page(done: bool, h: dict, checks: list, r: dict, d: dict, t: dict, sim: dict | None, standins: list) -> None:
    top(done, [s for s in standins if "dispute" in s],
        "**Dispute agent: the layer after money moves.** An agent who thinks a payment or a freeze was wrong files a "
        "dispute. The dispute agent receives the complaint with the risk service's own report on the payment, "
        "upholds or denies it, and orders the remedy: a refund, an unfreeze, or a held payment cleared to be sent "
        "again. The simulator records separately whether each claim was true.")
    n, rows, rem, m = h["disputes"], d["rows"], d["remedies"], d["model"]
    if not rows:
        st.info("No dispute has been filed or decided in this log yet.")
        return
    right_n, judged = sum(x["right"] is True for x in rows), sum(x["right"] is not None for x in rows)
    open_n = sum(x["decision"] is None for x in rows)
    tiles = [("disputes filed", len(rows), None), ("upheld", n["upheld"], None), ("denied", n["denied"], None),
             *([("sent to a human", n["human_review"], None)] if n["human_review"] else []),
             ("still open" if done else "waiting", open_n,
              "A decision is due a few town hours after the dispute is filed. A run that stops on its action cap "
              "leaves the last ones open; a decision that failed is counted here too."),
             ("right, by the simulator's label", f"{right_n} of {judged}",
              "Right means upheld when the simulator says the claim is true, or denied when it says it is false. "
              "Disputes not decided, or sent to a human, are not judged.")]
    for col, (name, value, why) in zip(st.columns([1] * (len(tiles) - 1) + [2]), tiles):
        col.metric(name, value, help=why)

    # Upholding a claim is half the job: the remedy is a payment, and risk management decides it like any other.
    st.subheader("Where the refunds went")
    asked, sent, got, stopped = (rem[k] for k in ("refunds_ordered", "refunds_sent", "refunds_approved",
                                                  "refunds_blocked"))
    cols = st.columns(4)
    cols[0].metric("refunds ordered", usd(asked["amount"]))
    cols[0].caption(f"in {asked['n']} upheld disputes")
    cols[1].metric("sent as refund payments", usd(sent["amount"]))
    cols[1].caption(f"{sent['n']} payments from the payee back to the claimant")
    cols[2].metric("reached the claimant", usd(got["amount"]))
    cols[2].caption(f"{got['n']} of {sent['n']} approved by risk management")
    cols[3].metric("stopped by risk management", usd(stopped["amount"]))
    cols[3].caption(f"{stopped['n']} of {sent['n']} held or rejected")
    if stopped["n"]:
        st.warning(f"**The dispute agent ordered {usd(asked['amount'])} back, and {usd(got['amount'])} of it reached "
                   f"the claimants.** Risk management decides a refund like any other payment, and it stopped "
                   f"{stopped['n']} of the {sent['n']}.")
    left, right = st.columns([3, 2])
    if rem["refunds_blocked_by"]:
        left.markdown("**Why risk management stopped them**")
        left.dataframe([{"outcome": x["outcome"], "rule": x["rule"], "refunds": x["n"], "dollars": x["amount"],
                         "reason": x["reason"]} for x in rem["refunds_blocked_by"]], width="stretch", hide_index=True,
                       column_config={"dollars": st.column_config.NumberColumn(format="dollar")})
    right.markdown("**Every remedy ordered**")
    if m["calls"]:
        model = (f"{m['calls']} calls over {m['disputes']} disputes; {m['retried']} disputes needed a retry and "
                 f"{m['invalid']} replies failed validation.")
    elif d["decided_by"] and not any("stub" in name for name in d["decided_by"]):
        model = "the dispute agent's model calls are not written to the shared log this page reads."
    else:
        model = "this log holds no model call for a dispute."
    right.markdown("".join(f"- **{what}:** {k:,}\n" for what, k in rem["orders"].items())
                   + ("" if rem["orders"] else "- none yet\n") + f"- **Model:** {model}")
    right.caption("A refund is taken from the payee, capped at what they hold, so less can be sent than was "
                  "ordered. It reaches the claimant only if risk management approves it.")

    st.subheader("How often it was right")
    st.dataframe([{"claimed": plain(x["category"]), **{k: x[k] for k in (
                     "filed", "claim true", "upheld", "denied", "human review", "undecided", "right", "wrong")
                     if k != "human review" or n["human_review"]}} for x in d["by_category"]],
                 width="stretch", hide_index=True)
    left, right = st.columns(2)
    matrix(left, "disputes", h["confusion_disputes"], ("claim true", "claim false"), ("upheld", "denied"))
    if not n["labelled"]:
        left.caption("No dispute in this log carries a label, so the matrix is empty.")
    wrong = [x for x in rows if x["right"] is False]
    right.subheader(f"The {len(wrong)} it got wrong" if wrong else "What it got wrong")
    if wrong:
        right.dataframe([{"dispute": x["id"], "claimed": plain(x["category"]), "verdict": x["verdict"],
                          "claim is": {True: "true", False: "false"}[x["claim"]], "its reason": x["reason"]}
                         for x in wrong], width="stretch", hide_index=True)
    else:
        right.caption("Nothing, among the disputes that were decided and carry a label." if judged else
                      "No decided dispute carries a label yet, so none can be judged.")

    st.subheader("Every dispute")
    st.dataframe([{"dispute": x["id"], "claimed": plain(x["category"]),
                   "claim is": {True: "true", False: "false", None: None}[x["claim"]],
                   "verdict": x["verdict"], "right": {True: "right", False: "wrong", None: None}[x["right"]],
                   "ordered": "; ".join(x["ordered"]) or None, "reason": x["reason"],
                   "what followed": "; ".join(x["followed"]) or None} for x in rows],
                 width="stretch", hide_index=True)
    st.caption("Verdict, right and ordered are read from the decision; what followed is the simulator's own record "
               "of carrying it out.")
    st.subheader("One dispute's decision")
    pick_trace(ss.events, {"Disputes": provenance.groups(ss.events, checks).get("Disputes", {})}, "dispute_")


def together_page(done: bool, h: dict, checks: list, r: dict, d: dict, t: dict, sim: dict | None, standins: list) -> None:
    top(done, standins,
        "**The safety layer between agents that pay each other.** Every payment one agent sends another passes "
        "through risk management before any money moves. When an agent says the layer got it wrong, the dispute "
        "agent rules on it, and its remedy goes back through risk management like any other payment. The town "
        "simulator supplies the agents on both sides.")
    failed = [c.name for c in checks if c.ok is False]
    pending = [c.name for c in checks if c.ok is None]
    if failed:
        st.error(f"{len(failed)} of {len(checks)} checks FAIL: " + "; ".join(failed))
    elif pending:
        st.warning(f"{len(checks) - len(pending)} of {len(checks)} checks pass. Pending: " + "; ".join(pending))
    else:
        st.success(f"All {len(checks)} checks pass")

    auto = t["autonomy"]
    n, b = auto["totals"], auto["budget"]
    st.markdown(f"**{n['agent alone']:,} of {sum(n.values()):,} decisions were made by an agent with no human in it.** "
                f"{n['reviewer role']:,} needed the reviewer role and {n['escalated']:,} went to a human.")

    st.subheader("What passes through the layer")
    st.plotly_chart(layer_figure(t["handoffs"]), key="layer", config={"displayModeBar": False})
    with st.expander("The same hand-offs, as a table"):
        st.dataframe([{"from": x["from"], "to": x["to"], "what": x["what"], "count": x["n"], "dollars": x["amount"]}
                      for x in t["handoffs"]], width="stretch")

    st.subheader("Acting alone, inside limits")
    st.dataframe([{"limit": c.name, "status": LIMIT[c.ok], "evidence in this run": c.detail} for c in auto["limits"]],
                 width="stretch")
    if b["investigations"]:
        st.caption(f"{b['investigations']} investigations: at most {b['most_model_calls']} model calls and "
                   f"{b['most_tool_calls']} tool calls in any one, {b['stopped_by_budget']} stopped by a budget.")
    st.dataframe([{"made by": x["kind"], "who": x["who"], "decision": x["what"], "count": x["n"]}
                  for x in auto["who"]], width="stretch")
    st.caption("The log records that a decision needed the reviewer role, not who filled it. In the town simulator "
               "that role is a rule-based compliance desk, not a person.")
    with st.expander(f"The {len(checks)} checks every run must pass"):
        st.dataframe([{"check": c.name, "status": STATUS[c.ok], "detail": c.detail} for c in checks], width="stretch")
        st.caption("These judge the log, not the agents' accuracy: a run can pass every check and still let fraud "
                   "through. The accuracy is on each agent's own page.")

    left, right = st.columns([3, 2])
    left.subheader("When each one is working")
    left.plotly_chart(lanes_figure(t["activity"]), key="lanes")
    right.subheader("Tools and services this run used")
    if t["tools"]:
        right.dataframe([{"used by": x["used by"], "what": x["what"], "calls": x["calls"]} for x in t["tools"]],
                        width="stretch")
        right.caption("Only what the run itself reports calling. A tool the code can call but this run did not is "
                      "not listed.")
    else:
        right.caption("This log names no model, tool or database.")

    st.subheader("One payment, through all three")
    pick_trace(ss.events, {"Through all three agents": t["journeys"], **provenance.groups(ss.events, checks)})


def debug_page(done: bool, h: dict, checks: list, *_: object) -> None:
    debug_view(ss.events, done, h, checks)


def sizes() -> tuple[int, int]:
    """How big both logs are right now: one stat per file."""
    def size(file: str) -> int:
        try:
            return os.path.getsize(file)
        except OSError:
            return 0
    return size(ss.tail.path), size(ss.sim_tail.path)


@st.fragment(run_every=FOLLOW_S)
def watch(clock_matters: bool) -> None:
    """All that runs on the timer. It draws nothing and asks for a redraw only when there is something new to
    show. Redrawing the page itself every tick kept a small host's CPU full with one idle tab open, and every
    page switch waited behind those redraws. The debug page of an unfinished run is the exception: "last
    written N s ago" and STALLED change with the clock, not with the log.

    A fragment's body also runs once inside the draw that places it. That first call only arms the watch;
    asking for a redraw from inside a draw would never end."""
    if not ss.armed:
        ss.armed = True
    elif clock_matters or sizes() != ss.sizes:
        st.rerun()


def page(draw):
    def run() -> None:
        ss.sizes, ss.armed = sizes(), False  # taken before the read, so bytes written during it are seen next tick
        state = load()
        if state:
            draw(*state)
        if follow:
            watch(clock_matters=draw is debug_page and not (state and state[0]))
    return run


PAGES = {"together": ("Safety layer", together_page), "town": ("Town simulator", town_page),
         "risk": ("Risk management", risk_page), "disputes": ("Dispute agent", dispute_page),
         "debug": ("Debug", debug_page)}
first = st.query_params.get("page") or ("debug" if st.query_params.get("debug") == "1" else "together")
first = first if first in PAGES else "together"
st.navigation([st.Page(page(draw), title=title, url_path=slug, default=slug == first)
               for slug, (title, draw) in PAGES.items()], position="top").run()
