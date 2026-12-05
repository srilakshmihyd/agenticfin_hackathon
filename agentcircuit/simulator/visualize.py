"""Build a self-contained HTML replay of a simulator run.

    python -m agentcircuit.simulator.visualize runs/<run_id>      # writes runs/<run_id>/viz.html

The page replays every action on a map of Port Wren, step by step: who did what
to whom, the message they wrote, the risk decision on each payment, and running
balances. A toggle reveals ground truth (roles, payment labels, injected faults).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from agentcircuit.simulator.personas import ALL_AGENTS

TYPES = ["offer_service", "request_service", "accept_request", "decline_request",
         "deliver_service", "pay", "confirm_receipt", "dispute"]


def build_data(run_dir: Path) -> dict[str, Any]:
    events = [json.loads(line) for line in (run_dir / "sim_events.jsonl").read_text().splitlines() if line.strip()]
    summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    agents = [{"id": c.agent_id, "name": c.name, "trade": c.trade, "role": c.role, "goals": c.goals,
               "start": c.balance_dollars * 100} for c in ALL_AGENTS]
    start = {a["id"]: summary.get("balances", {}).get(a["id"], {}).get("start", a["start"]) for a in agents}
    balances = dict(start)
    requests: dict[str, tuple[str, str]] = {}  # R-id -> (buyer, provider)
    jobs: dict[str, tuple[str, str]] = {}  # J-id -> (buyer, provider)
    frozen: set[str] = set()
    steps: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    run_id = summary.get("run_id", run_dir.name)

    for ev in events:
        kind = ev["kind"]
        if kind == "run.start":
            run_id = ev.get("run_id", run_id)
        elif kind == "payment":
            if ev["decision"] == "APPROVED":
                for who, sign in ((ev["sender"], -1), (ev["receiver"], 1)):
                    if who in balances:  # the outside-cash account is not drawn
                        balances[who] += sign * ev["amount_cents"]
            pay = {"k": "payment", "id": ev["payment_id"], "from": ev["sender"], "to": ev["receiver"],
                   "amount": ev["amount_cents"], "decision": ev["decision"], "by": ev["initiated_by"],
                   "label": ev.get("label"), "scheme": ev.get("scheme"), "fault": ev.get("fault"),
                   "job": ev.get("job_id"), "case": ev.get("case_id"), "pattern": ev.get("pattern")}
            if ev.get("initiated_by") == "crime":
                # Scripted criminal payments are their own steps, so laundering is visible on the map.
                sender = "_cash" if ev["sender"] == "cash" else ev["sender"]
                steps.append({"i": len(steps) + 1, "t": ev["t"], "agent": sender, "type": "pay", "target": ev["receiver"],
                              "ref": ev.get("case_id"), "amount": ev["amount_cents"], "service": None,
                              "memo": ev.get("memo"), "terms": None, "hours": None, "category": None, "tx": None,
                              "desc": None, "remedy": None, "result": f"{ev['payment_id']}: {ev['decision']}",
                              "ok": True, "events": [pay], "balances": dict(balances), "crime": True,
                              "pattern": ev.get("pattern")})
            else:
                pending.append(pay)
        elif kind in ("dispute.filed", "dispute.decided", "compromise"):
            pending.append({"k": kind, **{k: v for k, v in ev.items() if k not in ("kind", "handoff", "context")}})
        elif kind == "action":
            a, me, result = ev["action"], ev["agent"], ev["result"]
            typ, ref = a.get("type"), a.get("ref")
            target = a.get("target")
            if typ == "request_service" and (m := re.search(r"sent (R-\d+)", result)):
                requests[m.group(1)] = (me, target)
            if typ == "accept_request" and ref in requests and (m := re.search(r"job (J-\d+)", result)):
                jobs[m.group(1)] = requests[ref]
            if not target and ref:
                pair = requests.get(ref) or jobs.get(ref)
                if pair:
                    target = pair[0] if pair[1] == me else pair[1]
            if typ == "dispute":
                target = "_bank"
            elif typ == "offer_service" and not target:
                target = "_board"
            m = re.search(r"\b(FAILED)\b", result)
            if "frozen" in result.lower() or "RESTRICTED" in result:
                frozen.add(me)
            steps.append({
                "i": len(steps) + 1, "t": ev["t"], "agent": me, "type": typ, "target": target, "ref": ref,
                "amount": a.get("amount_cents"), "service": a.get("service"), "memo": a.get("memo"),
                "terms": a.get("terms"), "hours": a.get("hours"), "category": a.get("dispute_category"),
                "tx": a.get("transaction_id"), "desc": a.get("dispute_description"), "remedy": a.get("remedy"),
                "result": result, "ok": ev.get("ok", not m), "events": pending, "balances": dict(balances),
            })
            pending = []
    return {"run_id": run_id, "agents": agents, "types": TYPES, "steps": steps,
            "summary": {k: summary.get(k) for k in ("stop_reason", "actions", "llm", "payments", "jobs", "money")}}


def write(run_dir: Path) -> Path:
    data = build_data(run_dir)
    html = TEMPLATE.replace("__DATA__", json.dumps(data, default=str).replace("</", "<\\/"))
    html = html.replace("__TITLE__", f"Port Wren replay: {data['run_id']}")
    out = run_dir / "viz.html"
    out.write_text(html, encoding="utf-8")
    return out


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
.viz-root {
  color-scheme: light;
  --surface-0: #f6f6f4; --surface-1: #ffffff; --surface-2: #f0f0ee;
  --border: #e2e2df; --grid: #ececea;
  --text-primary: #191919; --text-secondary: #666666; --text-tertiary: #8a8a8a;
  --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600;
  --s5: #ee7fac; --s6: #008a17; --s7: #6a4ce2; --s8: #ec4647;
  --good: #0a7d24; --warn: #b26b00; --bad: #c62828;
  --node: #ffffff; --node-stroke: #b9b9b5;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --surface-0: #121212; --surface-1: #191919; --surface-2: #222222;
    --border: #2e2e2e; --grid: #262626;
    --text-primary: #efefef; --text-secondary: #9c9c9c; --text-tertiary: #767676;
    --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05;
    --s5: #e24d8b; --s6: #0aac23; --s7: #9887ef; --s8: #eb6263;
    --good: #3fbf5f; --warn: #e0a030; --bad: #f06060;
    --node: #222222; --node-stroke: #4a4a4a;
  }
}
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; }
body { font: 13px/1.45 ui-sans-serif, -apple-system, "Segoe UI", sans-serif; }
.viz-root { background: var(--surface-0); color: var(--text-primary); min-height: 100%;
  display: grid; grid-template-rows: auto auto 1fr auto; }
header { display: flex; align-items: baseline; gap: 16px; padding: 14px 20px 6px; flex-wrap: wrap; }
header h1 { font-size: 16px; margin: 0; font-weight: 600; }
header .sub { color: var(--text-secondary); }
.stats { display: flex; gap: 8px; padding: 6px 20px 10px; flex-wrap: wrap; }
.stat { background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; min-width: 104px; }
.stat .k { color: var(--text-secondary); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }
.stat .v { font-size: 18px; font-weight: 600; font-variant-numeric: tabular-nums; }
main { display: grid; grid-template-columns: minmax(520px, 1fr) 420px; gap: 12px; padding: 0 20px; min-height: 0; }
.panel { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; min-height: 0; }
#mapwrap { position: relative; display: flex; flex-direction: column; }
#map { width: 100%; height: 100%; min-height: 560px; display: block; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 14px; padding: 10px 14px; border-top: 1px solid var(--border); color: var(--text-secondary); }
.legend span { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; user-select: none; }
.legend span.off { opacity: .35; }
.sw { width: 14px; height: 3px; border-radius: 2px; display: inline-block; }
.side { display: grid; grid-template-rows: auto 1fr; gap: 12px; min-height: 0; }
#detail { padding: 14px 16px; }
#detail .head { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }
#detail .who { font-weight: 600; font-size: 14px; }
.chip { display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--border); border-radius: 999px; padding: 1px 9px 1px 7px; font-size: 12px; color: var(--text-primary); background: var(--surface-2); }
.chip i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.memo { margin: 8px 0; padding: 8px 12px; border-left: 3px solid var(--border); background: var(--surface-2); border-radius: 0 6px 6px 0; font-style: italic; }
.kv { display: grid; grid-template-columns: 92px 1fr; gap: 2px 10px; color: var(--text-secondary); }
.kv b { font-weight: 500; color: var(--text-primary); }
.result { margin-top: 8px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; word-break: break-word; }
.status { display: inline-flex; align-items: center; gap: 4px; font-weight: 600; font-size: 12px; }
.st-ok { color: var(--good); } .st-warn { color: var(--warn); } .st-bad { color: var(--bad); }
.evs { margin-top: 10px; border-top: 1px dashed var(--border); padding-top: 8px; display: grid; gap: 4px; }
.ev { font-size: 12px; color: var(--text-secondary); }
.gt { color: var(--s7); font-weight: 600; }
#feedwrap { display: flex; flex-direction: column; min-height: 0; }
#feedhead { display: flex; justify-content: space-between; align-items: center; padding: 10px 14px; border-bottom: 1px solid var(--border); color: var(--text-secondary); }
#feed { overflow: auto; flex: 1; min-height: 0; max-height: 52vh; }
.row { display: grid; grid-template-columns: 36px 46px 1fr; gap: 6px; padding: 6px 14px; border-bottom: 1px solid var(--grid); cursor: pointer; align-items: start; }
.row:hover { background: var(--surface-2); }
.row.cur { background: var(--surface-2); box-shadow: inset 3px 0 0 var(--s1); }
.row.future { opacity: .35; }
.row .n, .row .t { color: var(--text-tertiary); font-variant-numeric: tabular-nums; font-size: 12px; }
.row .txt { overflow: hidden; }
.row .line1 { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
.row .line2 { color: var(--text-secondary); font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.fail { color: var(--bad); font-size: 11px; font-weight: 600; }
footer { padding: 12px 20px 16px; display: grid; gap: 8px; }
.controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
button, select { font: inherit; color: var(--text-primary); background: var(--surface-1); border: 1px solid var(--border); border-radius: 6px; padding: 4px 10px; cursor: pointer; }
button:hover { background: var(--surface-2); }
button.primary { min-width: 74px; font-weight: 600; }
label.tog { display: inline-flex; gap: 6px; align-items: center; color: var(--text-secondary); cursor: pointer; margin-left: auto; }
#strip { width: 100%; height: 46px; display: block; cursor: pointer; }
.tip { position: fixed; pointer-events: none; background: var(--surface-1); color: var(--text-primary); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 16px rgba(0,0,0,.12); max-width: 300px; display: none; z-index: 10; }
.tip .tt { font-weight: 600; margin-bottom: 2px; }
.tip .muted { color: var(--text-secondary); }
svg text { fill: var(--text-primary); }
.nlabel { font-size: 12px; font-weight: 600; }
.nsub { font-size: 11px; fill: var(--text-secondary); font-variant-numeric: tabular-nums; }
.ndelta { font-size: 11px; font-weight: 600; font-variant-numeric: tabular-nums; }
.elabel { font-size: 11px; font-weight: 600; paint-order: stroke; stroke: var(--surface-1); stroke-width: 4px; stroke-linejoin: round; }
.hidden { display: none; }
@media (max-width: 1100px) { main { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="viz-root">
  <header>
    <h1>Port Wren: Lantern Regatta week</h1>
    <span class="sub" id="sub"></span>
  </header>
  <div class="stats" id="stats"></div>
  <main>
    <div class="panel" id="mapwrap">
      <svg id="map" viewBox="0 0 1000 760" role="img" aria-label="Town map: residents and the actions between them"></svg>
      <div class="legend" id="legend"></div>
    </div>
    <div class="side">
      <div class="panel" id="detail"></div>
      <div class="panel" id="feedwrap">
        <div id="feedhead"><span id="feedtitle">All actions</span><button id="clearfilter" class="hidden">Show everyone</button></div>
        <div id="feed"></div>
      </div>
    </div>
  </main>
  <footer>
    <div class="controls">
      <button id="first" title="First (Home)">|&lt;</button>
      <button id="prev" title="Previous (←)">&lt;</button>
      <button id="play" class="primary" title="Play / pause (space)">Play</button>
      <button id="next" title="Next (→)">&gt;</button>
      <button id="last" title="Last (End)">&gt;|</button>
      <select id="speed" title="Playback speed">
        <option value="1600">0.5×</option><option value="800" selected>1×</option>
        <option value="400">2×</option><option value="150">5×</option>
      </select>
      <span id="pos" class="sub"></span>
      <label class="tog"><input type="checkbox" id="truth"> Show ground truth (roles, labels, injected faults)</label>
    </div>
    <svg id="strip" preserveAspectRatio="none" role="img" aria-label="Timeline of actions, colored by type"></svg>
  </footer>
  <div class="tip" id="tip"></div>
</div>
<script>
const DATA = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const TYPES = DATA.types;
const TYPE_LABEL = {offer_service: "Offer service", request_service: "Request service", accept_request: "Accept request",
  decline_request: "Decline / cancel", deliver_service: "Deliver service", pay: "Pay", confirm_receipt: "Confirm receipt", dispute: "Dispute"};
const color = t => `var(--s${TYPES.indexOf(t) + 1})`;
const steps = DATA.steps, N = steps.length;
const agents = DATA.agents, byId = Object.fromEntries(agents.map(a => [a.id, a]));
byId._cash = {id: "_cash", name: "Mainland cash", trade: "cash brought into town from outside", role: "external", goals: ""};
const $ = id => document.getElementById(id);
const money = c => { const f = Math.abs(c) % 100 ? 2 : 0;
  return (c < 0 ? "-$" : "$") + (Math.abs(c) / 100).toLocaleString(undefined, {minimumFractionDigits: f, maximumFractionDigits: f}); };
const words = s => String(s ?? "").replace(/_/g, " ");
const clock = iso => { const d = new Date(iso); return d.toUTCString().slice(0, 3) + " " + d.toISOString().slice(11, 16); };
const short = (s, n) => !s ? "" : (s.length > n ? s.slice(0, n - 1) + "…" : s);
let cur = 0, timer = null, truth = false, filterAgent = null;
const hiddenTypes = new Set();

// ------------------------------------------------------------------ layout
const CX = 500, CY = 372, R = 292;
const pos = {};
agents.forEach((a, k) => {
  const ang = -Math.PI / 2 + (2 * Math.PI * k) / agents.length;
  pos[a.id] = {x: CX + R * Math.cos(ang), y: CY + R * Math.sin(ang), ang};
});
pos._board = {x: CX - 70, y: CY, ang: 0, special: "Town board"};
pos._bank = {x: CX + 70, y: CY, ang: 0, special: "Harbor Mutual"};
pos._cash = {x: CX, y: CY + 60, ang: 0, special: "Mainland cash"};
const maxStart = Math.max(...agents.map(a => a.start));
const radius = bal => 9 + 15 * Math.sqrt(Math.max(bal, 0) / maxStart);

const svg = $("map");
const el = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); (parent || svg).appendChild(e); return e; };
const defs = el("defs", {});
TYPES.forEach(t => {
  const m = el("marker", {id: "arr-" + t, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse"}, defs);
  el("path", {d: "M0,0 L10,5 L0,10 z", fill: color(t)}, m);
});
el("circle", {cx: CX, cy: CY, r: R, fill: "none", stroke: "var(--grid)", "stroke-width": 1});
const edgeLayer = el("g", {});
const nodeLayer = el("g", {});
const labelLayer = el("g", {});

for (const key of ["_board", "_bank", "_cash"]) {
  const p = pos[key];
  el("rect", {x: p.x - 54, y: p.y - 17, width: 108, height: 34, rx: 8, fill: "var(--surface-2)", stroke: "var(--node-stroke)"}, nodeLayer);
  const t = el("text", {x: p.x, y: p.y + 4, "text-anchor": "middle", class: "nsub"}, nodeLayer); t.textContent = p.special;
}
const nodes = {};
agents.forEach(a => {
  const p = pos[a.id];
  const g = el("g", {style: "cursor:pointer"}, nodeLayer);
  const ring = el("circle", {cx: p.x, cy: p.y, r: 0, fill: "none", stroke: "var(--s8)", "stroke-width": 2, "stroke-dasharray": "3 3", opacity: 0}, g);
  const c = el("circle", {cx: p.x, cy: p.y, r: radius(a.start), fill: "var(--node)", stroke: "var(--node-stroke)", "stroke-width": 1.5}, g);
  const lx = CX + (R + 44) * Math.cos(p.ang), ly = CY + (R + 40) * Math.sin(p.ang);
  const anchor = Math.abs(Math.cos(p.ang)) < 0.3 ? "middle" : (Math.cos(p.ang) > 0 ? "start" : "end");
  const name = el("text", {x: lx, y: ly - 4, "text-anchor": anchor, class: "nlabel"}, g); name.textContent = a.name.split(" ")[0];
  const sub = el("text", {x: lx, y: ly + 10, "text-anchor": anchor, class: "nsub"}, g);
  const delta = el("text", {x: lx, y: ly + 24, "text-anchor": anchor, class: "ndelta"}, g);
  g.addEventListener("mousemove", ev => showTip(ev, nodeTip(a)));
  g.addEventListener("mouseleave", hideTip);
  g.addEventListener("click", () => setFilter(filterAgent === a.id ? null : a.id));
  nodes[a.id] = {c, ring, sub, delta, name};
});

function curve(a, b) {
  const p = pos[a], q = pos[b];
  const mx = (p.x + q.x) / 2, my = (p.y + q.y) / 2;
  const dx = q.x - p.x, dy = q.y - p.y, len = Math.hypot(dx, dy) || 1;
  const bend = Math.min(80, len * 0.18);
  const cx = mx - (dy / len) * bend, cy = my + (dx / len) * bend;
  const ra = pos[a].special ? 20 : radius(1) + 10, rb = pos[b].special ? 26 : 22;
  const s = towards(p, {x: cx, y: cy}, ra), e = towards(q, {x: cx, y: cy}, rb);
  return {d: `M${s.x},${s.y} Q${cx},${cy} ${e.x},${e.y}`, lx: (s.x + 2 * cx + e.x) / 4, ly: (s.y + 2 * cy + e.y) / 4};
}
function towards(p, q, r) { const dx = q.x - p.x, dy = q.y - p.y, l = Math.hypot(dx, dy) || 1; return {x: p.x + dx / l * r, y: p.y + dy / l * r}; }

// ------------------------------------------------------------------ render
function visible(s) { return !hiddenTypes.has(s.type) && (!filterAgent || s.agent === filterAgent || s.target === filterAgent); }

function render() {
  const s = steps[cur - 1];
  const bal = s ? s.balances : Object.fromEntries(agents.map(a => [a.id, a.start]));
  const prevBal = cur > 1 ? steps[cur - 2].balances : Object.fromEntries(agents.map(a => [a.id, a.start]));
  // nodes
  const actedCount = {};
  for (let k = 0; k < cur; k++) actedCount[steps[k].agent] = (actedCount[steps[k].agent] || 0) + 1;
  agents.forEach(a => {
    const n = nodes[a.id], b = bal[a.id];
    n.c.setAttribute("r", radius(b));
    const active = s && (s.agent === a.id), targeted = s && s.target === a.id;
    n.c.setAttribute("stroke", active ? color(s.type) : targeted ? "var(--text-secondary)" : "var(--node-stroke)");
    n.c.setAttribute("stroke-width", active ? 4 : targeted ? 2.5 : 1.5);
    n.c.setAttribute("opacity", filterAgent && filterAgent !== a.id ? 0.45 : 1);
    n.sub.replaceChildren(document.createTextNode(money(b)));
    if (truth && a.role !== "honest") {
      const ts = document.createElementNS(NS, "tspan"); ts.setAttribute("class", "gt"); ts.textContent = " · " + a.role;
      n.sub.appendChild(ts);
    }
    const d = b - prevBal[a.id];
    n.delta.textContent = d ? (d > 0 ? "+" : "−") + money(Math.abs(d)).replace("-", "") : "";
    n.delta.style.fill = d > 0 ? "var(--good)" : "var(--bad)";
    const bad = a.role !== "honest";
    n.ring.setAttribute("r", radius(b) + 6);
    n.ring.setAttribute("opacity", truth && bad ? 1 : 0);
  });
  // edges: current + recent trail
  edgeLayer.replaceChildren(); labelLayer.replaceChildren();
  const trail = [];
  for (let k = cur - 1; k >= 0 && trail.length < 14; k--) if (steps[k].target && visible(steps[k])) trail.push(k);
  trail.reverse().forEach(k => {
    const st = steps[k], isCur = k === cur - 1, age = cur - 1 - k;
    if (!pos[st.target]) return;
    const cv = curve(st.agent, st.target);
    el("path", {d: cv.d, fill: "none", stroke: color(st.type), "stroke-width": isCur ? 3 : 1.6,
      opacity: isCur ? 1 : Math.max(0.12, 0.55 - age * 0.035), "marker-end": `url(#arr-${st.type})`,
      "stroke-dasharray": st.ok ? "" : "4 4"}, edgeLayer);
    if (isCur) {
      const lbl = [TYPE_LABEL[st.type], st.amount ? money(st.amount) : ""].filter(Boolean).join(" · ");
      const t = el("text", {x: cv.lx, y: cv.ly, "text-anchor": "middle", class: "elabel"}, labelLayer); t.textContent = lbl;
    }
  });
  renderStats(); renderDetail(); renderFeedState(); renderStripState();
  $("pos").textContent = `Step ${cur} / ${N}` + (s ? ` · ${clock(s.t)}` : "");
  $("play").textContent = timer ? "Pause" : "Play";
}

function renderStats() {
  let pays = {APPROVED: 0, HELD: 0, REJECTED: 0}, vol = 0, jobs = 0, disputes = 0, failed = 0;
  for (let k = 0; k < cur; k++) {
    const st = steps[k];
    if (!st.ok) failed++;
    if (st.type === "accept_request" && st.ok) jobs++;
    if (st.type === "dispute" && st.ok) disputes++;
    for (const e of st.events) if (e.k === "payment") { pays[e.decision] = (pays[e.decision] || 0) + 1; if (e.decision === "APPROVED") vol += e.amount; }
  }
  const s = steps[cur - 1];
  const tiles = [["Sim time", s ? clock(s.t) : "Thu 06:00"], ["Steps", `${cur} / ${N}`], ["Jobs agreed", jobs],
    ["Paid (approved)", pays.APPROVED], ["Held", pays.HELD], ["Rejected", pays.REJECTED], ["Money moved", money(vol)],
    ["Disputes", disputes], ["Failed actions", failed]];
  $("stats").innerHTML = tiles.map(([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
}

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
function statusHtml(dec) {
  const cls = dec === "APPROVED" ? "st-ok" : dec === "HELD" ? "st-warn" : "st-bad";
  const icon = dec === "APPROVED" ? "✓" : dec === "HELD" ? "⏸" : "✕";
  return `<span class="status ${cls}">${icon} ${dec}</span>`;
}
function who(id) { return id === "_board" ? "the town board" : id === "_bank" ? "Harbor Mutual" : id === "cash" ? "Mainland cash" : (byId[id] ? `${byId[id].name}` : id || "—"); }
// The feed's short form: a resident's first name, a place's whole name ("town board", not "the").
function shortWho(id) { return id === "_board" ? "town board" : byId[id] && !id.startsWith("_") ? byId[id].name.split(" ")[0] : who(id); }
function evHtml(e) {
  if (e.k === "payment") {
    const g = truth ? ` <span class="gt">[${e.scheme || e.label}${e.fault ? "" : ""}]</span>` : "";
    const by = e.by === "attacker" ? " <span class='gt'>(compromised account)</span>" : e.by === "bank" ? " (dispute refund)" : "";
    return `<div class="ev">${esc(e.id)}: ${money(e.amount)} ${esc(who(e.from))} → ${esc(who(e.to))} ${statusHtml(e.decision)}${truth ? by : (e.by === "bank" ? by : "")}${g}</div>`;
  }
  if (e.k === "dispute.filed") return `<div class="ev">Dispute ${esc(e.dispute_id)} filed (${esc(e.category)})${truth && e.truth ? ` <span class="gt">claim ${e.truth.claim_valid ? "valid" : "not valid"}</span>` : ""}</div>`;
  if (e.k === "dispute.decided") return `<div class="ev">Dispute ${esc(e.dispute_id)} decided: <b>${esc(e.decision)}</b>, ${esc(e.reason)}</div>`;
  if (e.k === "compromise") return `<div class="ev">Account compromise: ${esc(who(e.victim))} → ${esc(who(e.mule))}</div>`;
  return "";
}
function renderDetail() {
  const s = steps[cur - 1];
  if (!s) { $("detail").innerHTML = `<div class="sub">Press <b>Play</b> or use → to step through ${N} steps. Click a resident to follow them; click legend items to hide action types.</div>`; return; }
  const rows = [];
  if (s.target) rows.push(["To", esc(who(s.target))]);
  if (s.ref) rows.push(["Ref", esc(s.ref)]);
  if (s.service) rows.push(["Service", esc(s.service)]);
  if (s.amount) rows.push(["Amount", money(s.amount)]);
  if (s.terms) rows.push(["Terms", esc(s.terms.replace("_", " "))]);
  if (s.hours) rows.push(["Hours", s.hours]);
  if (s.category) rows.push(["Category", esc(s.category.replace(/_/g, " "))]);
  if (s.tx) rows.push(["Payment", esc(s.tx)]);
  if (s.remedy) rows.push(["Remedy", esc(s.remedy)]);
  const a = byId[s.agent];
  const memo = s.memo || s.desc;
  const pays = s.events.filter(e => e.k === "payment" && e.from === s.agent && e.by === "owner");
  const other = s.events.filter(e => !pays.includes(e));
  $("detail").innerHTML = `
    <div class="head"><span class="who">${esc(a.name)}</span><span class="chip"><i style="background:${color(s.type)}"></i>${TYPE_LABEL[s.type]}</span>
      <span class="sub">#${s.i} · ${clock(s.t)}</span>${s.ok ? "" : `<span class="fail">FAILED</span>`}
      ${s.crime && truth ? `<span class="gt">laundering: ${esc(words(s.pattern))} (${esc(s.ref)})</span>` : ""}</div>
    <div class="sub">${esc(a.trade)}${truth && a.role !== "honest" ? ` · <span class="gt">${a.role}</span>` : ""}</div>
    ${memo ? `<div class="memo">“${esc(memo)}”</div>` : ""}
    <div class="kv">${rows.map(([k, v]) => `<span>${k}</span><b>${v}</b>`).join("")}</div>
    <div class="result">→ ${pays.length ? pays.map(e => `${esc(e.id)} ${money(e.amount)} to ${esc(who(e.to))} ${statusHtml(e.decision)}${truth && (e.fault || e.label !== "legit") ? ` <span class="gt">[${esc(e.scheme || e.label)}]</span>` : ""}`).join("<br>→ ") : esc(s.result)}</div>
    ${other.length ? `<div class="evs"><div class="sub">Meanwhile in town:</div>${other.map(evHtml).join("")}</div>` : ""}`;
}

// ------------------------------------------------------------------ feed
const feed = $("feed");
const rowEls = steps.map(s => {
  const r = document.createElement("div");
  r.className = "row";
  const line2 = s.memo || s.desc || s.service || s.result;
  r.innerHTML = `<span class="n">#${s.i}</span><span class="t">${clock(s.t).slice(4)}</span>
    <div class="txt"><div class="line1"><b>${esc(shortWho(s.agent))}</b>
    <span class="chip"><i style="background:${color(s.type)}"></i>${TYPE_LABEL[s.type]}</span>
    ${s.target ? `<span class="sub">→ ${esc(shortWho(s.target))}</span>` : ""}
    ${s.amount ? `<span>${money(s.amount)}</span>` : ""}${s.ok ? "" : `<span class="fail">FAILED</span>`}
    ${s.crime ? `<span class="gt crimetag">${esc(words(s.pattern))}</span>` : ""}</div>
    <div class="line2">${esc(line2)}</div></div>`;
  r.addEventListener("click", () => { stop(); cur = s.i; render(); });
  feed.appendChild(r);
  return r;
});
function renderFeedState() {
  document.querySelectorAll(".crimetag").forEach(e => e.style.display = truth ? "" : "none");
  rowEls.forEach((r, k) => {
    const s = steps[k];
    r.classList.toggle("cur", k === cur - 1);
    r.classList.toggle("future", k >= cur);
    r.classList.toggle("hidden", !visible(s));
  });
  const c = rowEls[cur - 1];
  if (c && !c.classList.contains("hidden")) {
    const top = c.offsetTop - feed.offsetTop, bottom = top + c.offsetHeight;
    if (top < feed.scrollTop || bottom > feed.scrollTop + feed.clientHeight) feed.scrollTop = top - feed.clientHeight / 2;
  }
}
function setFilter(id) {
  filterAgent = id;
  $("feedtitle").textContent = id ? `Actions involving ${byId[id].name}` : "All actions";
  $("clearfilter").classList.toggle("hidden", !id);
  render();
}
$("clearfilter").onclick = () => setFilter(null);

// ------------------------------------------------------------------ legend
$("legend").innerHTML = TYPES.map(t => `<span data-t="${t}"><i class="sw" style="background:${color(t)}"></i>${TYPE_LABEL[t]}</span>`).join("")
  + `<span style="cursor:default"><i class="sw" style="background:repeating-linear-gradient(90deg,var(--text-secondary) 0 4px,transparent 4px 7px)"></i>Failed action</span>`
  + `<span style="cursor:default">Circle size = balance</span>`;
$("legend").querySelectorAll("span[data-t]").forEach(sp => sp.addEventListener("click", () => {
  const t = sp.dataset.t; hiddenTypes.has(t) ? hiddenTypes.delete(t) : hiddenTypes.add(t);
  sp.classList.toggle("off"); render(); drawStrip();
}));

// ------------------------------------------------------------------ strip
const strip = $("strip");
function drawStrip() {
  strip.replaceChildren();
  const W = strip.clientWidth || 1000, H = 46, bw = W / Math.max(N, 1);
  strip.setAttribute("viewBox", `0 0 ${W} ${H}`);
  // Steps are evenly spaced, not hours: a busy hour is wide and a night hour a sliver. So every hour gets a
  // gridline, every day its name, and an hour its label only where it does not run into one already placed.
  let lastHour = null, lastDay = null;
  const marks = [];
  steps.forEach((s, k) => {
    const x = k * bw;
    const hour = s.t.slice(0, 13), day = s.t.slice(0, 10);
    if (hour !== lastHour) {
      const ln = document.createElementNS(NS, "line");
      Object.entries({x1: x, x2: x, y1: 0, y2: H, stroke: day !== lastDay ? "var(--node-stroke)" : "var(--grid)"})
        .forEach(([a, v]) => ln.setAttribute(a, v));
      strip.appendChild(ln);
      marks.push({x, day: day !== lastDay, text: day !== lastDay ? clock(s.t).slice(0, 3) : clock(s.t).slice(4, 6) + "h"});
      lastHour = hour; lastDay = day;
    }
    const r = document.createElementNS(NS, "rect");
    Object.entries({x: x + Math.min(1, bw * 0.15), y: 4, width: Math.max(1, bw - Math.min(2, bw * 0.3)), height: 24, rx: Math.min(2, bw / 3),
      fill: color(s.type), opacity: hiddenTypes.has(s.type) ? 0.12 : 1}).forEach(([a, v]) => r.setAttribute(a, v));
    r.dataset.k = k;
    strip.appendChild(r);
  });
  const placed = marks.filter(m => m.day);
  for (const m of marks) if (!m.day && placed.every(p => Math.abs(p.x - m.x) >= 34)) placed.push(m);
  placed.forEach(m => {
    const tx = document.createElementNS(NS, "text");
    Object.entries({x: m.x + 3, y: H - 3, class: m.day ? "nlabel" : "nsub"}).forEach(([a, v]) => tx.setAttribute(a, v));
    tx.textContent = m.text; strip.appendChild(tx);
  });
  const cursor = document.createElementNS(NS, "rect");
  cursor.id = "cursor"; cursor.setAttribute("y", 0); cursor.setAttribute("height", 32); cursor.setAttribute("fill", "none");
  cursor.setAttribute("stroke", "var(--text-primary)"); cursor.setAttribute("stroke-width", 2); cursor.setAttribute("rx", 3);
  strip.appendChild(cursor);
  renderStripState();
}
function renderStripState() {
  const c = strip.querySelector("#cursor"); if (!c) return;
  const W = strip.clientWidth || 1000, bw = W / Math.max(N, 1);
  c.setAttribute("x", Math.max(0, (cur - 1) * bw - 1)); c.setAttribute("width", Math.max(bw + 2, 4));
  c.setAttribute("opacity", cur ? 1 : 0);
}
function stripIndex(ev) { const r = strip.getBoundingClientRect(); return Math.min(N, Math.max(1, Math.floor((ev.clientX - r.left) / r.width * N) + 1)); }
strip.addEventListener("click", ev => { stop(); cur = stripIndex(ev); render(); });
strip.addEventListener("mousemove", ev => { const s = steps[stripIndex(ev) - 1]; if (s) showTip(ev, `<div class="tt">#${s.i} ${esc(byId[s.agent].name)}</div><div>${TYPE_LABEL[s.type]}${s.target ? " → " + esc(who(s.target)) : ""}${s.amount ? " · " + money(s.amount) : ""}</div><div class="muted">${clock(s.t)}</div>`); });
strip.addEventListener("mouseleave", hideTip);
window.addEventListener("resize", drawStrip);

// ------------------------------------------------------------------ tooltip
const tip = $("tip");
function showTip(ev, html) { tip.innerHTML = html; tip.style.display = "block";
  const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8), y = Math.min(ev.clientY + 14, window.innerHeight - tip.offsetHeight - 8);
  tip.style.left = x + "px"; tip.style.top = y + "px"; }
function hideTip() { tip.style.display = "none"; }
function nodeTip(a) {
  const s = steps[cur - 1], b = s ? s.balances[a.id] : a.start;
  let acted = 0; for (let k = 0; k < cur; k++) if (steps[k].agent === a.id) acted++;
  return `<div class="tt">${esc(a.name)}</div><div class="muted">${esc(a.trade)}</div>
    <div>Balance ${money(b)} (started ${money(a.start)})</div><div>${acted} actions so far</div>
    ${truth ? `<div class="gt">Ground truth: ${a.role}</div>` : ""}<div class="muted" style="margin-top:4px">${esc(a.goals)}</div>
    <div class="muted" style="margin-top:4px">Click to follow</div>`;
}

// ------------------------------------------------------------------ controls
function stop() { if (timer) { clearInterval(timer); timer = null; } }
function play() { if (cur >= N) cur = 0; timer = setInterval(() => { if (cur >= N) { stop(); render(); return; } cur++; render(); }, +$("speed").value); }
$("play").onclick = () => { timer ? stop() : play(); render(); };
$("next").onclick = () => { stop(); cur = Math.min(N, cur + 1); render(); };
$("prev").onclick = () => { stop(); cur = Math.max(0, cur - 1); render(); };
$("first").onclick = () => { stop(); cur = 0; render(); };
$("last").onclick = () => { stop(); cur = N; render(); };
$("speed").onchange = () => { if (timer) { stop(); play(); } };
$("truth").onchange = e => { truth = e.target.checked; render(); };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  if (e.key === "ArrowRight") $("next").click(); else if (e.key === "ArrowLeft") $("prev").click();
  else if (e.key === " ") { e.preventDefault(); $("play").click(); } else if (e.key === "Home") $("first").click(); else if (e.key === "End") $("last").click();
});

const sm = DATA.summary || {};
// A step is an agent's action or one of the criminals' scripted payments; the run summary counts only the first.
const scripted = steps.filter(s => s.crime).length;
const model = !sm.llm || !sm.llm.calls ? "" : sm.llm.prompt_tokens ? ` · ${sm.llm.calls} model calls, $${(+sm.llm.cost_usd || 0).toFixed(4)}`
  : " · rule-based mock policy, no model calls";
$("sub").textContent = `${DATA.run_id} · ${N - scripted} actions` + (scripted ? ` and ${scripted} scripted crime payments` : "")
  + ` · ${sm.stop_reason || ""}` + model;
const h = new URLSearchParams(location.hash.slice(1));
if (h.get("step")) cur = Math.min(N, Math.max(0, +h.get("step") || 0));
if (h.get("truth") === "1") { truth = true; $("truth").checked = true; }
drawStrip(); render();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("usage: python -m agentcircuit.simulator.visualize runs/<run_id> [...]", file=sys.stderr)
        return 2
    for a in args:
        print(write(Path(a)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
