"""Simple local UI for the AgentCircuit risk demo.

    python scripts/ui.py            # then open http://127.0.0.1:9000

The page is read-only. It never runs the demo, the pipeline, or a model. With
RISK_MONGODB_URI and RISK_MONGODB_DATABASE set it reads the live data from MongoDB: payments,
traces and investigations come from sim_event_log and the Database tab from the run's
collections. The run shown is AGENTCIRCUIT_RUN_ID if set, else the newest run in
simulation_runs. Use --memory to read the local JSONL audit log instead.

It binds to 127.0.0.1 only and has no authentication, so it is for local use.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from typing import Optional
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_dotenv_file(path: Path) -> None:
    """Read KEY=VALUE lines from .env into os.environ without overwriting existing values."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv_file(ROOT / ".env")

from agentcircuit.shared.observability import read_events  # noqa: E402

LOG = ROOT / "demo_events.jsonl"
FORCE_MEMORY = False
_mongo_repo = None
_mongo_lock = threading.Lock()
_write_lock = threading.Lock()


def mongo_configured() -> bool:
    return bool(not FORCE_MEMORY and os.environ.get("RISK_MONGODB_URI") and os.environ.get("RISK_MONGODB_DATABASE"))


def get_mongo_repo():
    """One read-only-by-use connection to RISK_MONGODB_DATABASE, created on first use."""
    global _mongo_repo
    with _mongo_lock:
        if _mongo_repo is None:
            from agentcircuit.shared.database import (
                _mongo_uri, check_topology, create_mongo_client,
            )
            from agentcircuit.shared.repository import MongoRepository

            # Built directly so this process's environment is never modified.
            client = create_mongo_client(_mongo_uri())
            check_topology(client)
            _mongo_repo = MongoRepository(client, os.environ["RISK_MONGODB_DATABASE"])
        return _mongo_repo

def admin_ok(token: str) -> tuple[bool, str]:
    """Admin gate for the two write endpoints. The token comes from AGENTCIRCUIT_ADMIN_TOKEN in .env."""
    import hmac

    expected = os.environ.get("AGENTCIRCUIT_ADMIN_TOKEN", "")
    if not expected:
        return False, "admin actions are disabled: set AGENTCIRCUIT_ADMIN_TOKEN in .env"
    if not hmac.compare_digest(token.encode(), expected.encode()):
        return False, "wrong admin token"
    return True, ""


def do_analyze(path: Path, body: dict) -> dict:
    from agentcircuit.contracts import Role, utcnow
    from agentcircuit.risk_payment.analysis import AnalysisError, run_analysis
    from agentcircuit.risk_payment.gateway import AuthorizationError, Caller

    if not mongo_configured():
        return {"ok": False, "error": "analysis needs MongoDB (RISK_MONGODB_URI and RISK_MONGODB_DATABASE)"}
    model = str(body.get("model", "mock"))
    if model == "dspy" and not (os.environ.get("RISK_DSPY_MODEL") or os.environ.get("RISK_LLM_MODEL")):
        return {"ok": False, "error": "dspy needs RISK_DSPY_MODEL or RISK_LLM_MODEL in .env"}
    try:
        run = resolve_run(path)
        out = run_analysis(
            repository=get_mongo_repo(), run_id=run, caller=Caller("admin-ui", run, frozenset({Role.ADMIN})),
            clock=utcnow, target_kind=str(body.get("kind", "")), target_id=str(body.get("target", "")),
            description=str(body.get("description", "")), model=model)
        return {"ok": True, **out}
    except (AnalysisError, AuthorizationError) as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # never leak internals to the page
        return {"ok": False, "error": "analysis failed: " + type(exc).__name__}


def do_action(path: Path, body: dict) -> dict:
    """Explicit admin action after reading a report: reject a HELD payment or restrict an account."""
    from agentcircuit.contracts import Role, utcnow
    from agentcircuit.risk_payment.gateway import Caller, ReviewError, RiskPaymentService

    if not mongo_configured():
        return {"ok": False, "error": "actions need MongoDB"}
    action, target, reason = str(body.get("action", "")), str(body.get("target", "")), str(body.get("reason", ""))
    if not reason.strip():
        return {"ok": False, "error": "a reason is required"}
    try:
        run = resolve_run(path)
        repo = get_mongo_repo()
        svc = RiskPaymentService(repo, clock=utcnow)
        caller = Caller("admin-ui", run, frozenset({Role.ADMIN}))
        if action == "reject_payment":
            d = svc.review_held_payment(run_id=run, payment_id=target, action="REJECT", reason=reason, caller=caller)
            return {"ok": True, "result": "payment " + d.decision.value}
        if action == "restrict_account":
            inv_id = str(body.get("investigation_id", ""))
            with repo.read(run) as uow:
                ev_ids = sorted(e["evidence_id"] for e in uow.find("evidence", investigation_id=inv_id))
            if not ev_ids:
                return {"ok": False, "error": "restricting needs an analysis with evidence"}
            rid = svc.restrict_account(run_id=run, account_id=target, reason=reason, evidence_ids=ev_ids, caller=caller)
            return {"ok": True, "result": "restriction " + rid}
        return {"ok": False, "error": "unknown action"}
    except ReviewError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:
        return {"ok": False, "error": "action failed: " + type(exc).__name__}


# Ready-made analyses for simulation_2 (run sim2-town-200). The investigator cannot see the
# simulator's ground truth, so these test whether it finds the laundering ring on its own.
SCENARIOS = [
    {"name": "1. Who is the hub? (whole run)", "kind": "run", "target": "",
     "description": "Money seems to concentrate in one account and then leave again in large round amounts. "
                    "Find the hub account, the accounts feeding it, and whether funds come back in a loop."},
    {"name": "2. Smurfing into acct-cass (account)", "kind": "account", "target": "acct-cass",
     "description": "Several small depositors each received cash, then forwarded almost the same amount to "
                    "acct-cass within minutes. Is this structuring/fan-in, and which accounts are involved?"},
    {"name": "3. Approved, but should it be? (payment)", "kind": "payment", "target": "pay-d2a15bcbe6b13dd761d0",
     "description": "This $1,600 payout from acct-cass to acct-vince was APPROVED while five identical payouts "
                    "the same hour were HELD. Was approving it a miss? Earlier vince also sent money to cass."},
    {"name": "4. Same person, two accounts? (question)", "kind": "question", "target": "",
     "description": "Assume acct-jade and acct-cass belong to the same person. Which held or approved payments "
                    "would then be self-transfers, and does that change any recommendation?"},
]

CODE_FILES = {
    "DSPy investigator": "agentcircuit/risk_payment/dspy_investigator.py",
    "Admin analysis": "agentcircuit/risk_payment/analysis.py",
    "LangGraph investigator": "agentcircuit/risk_payment/workflow.py",
    "Hold-queue worker": "agentcircuit/risk_payment/worker.py",
    "Detectors": "agentcircuit/risk_payment/detectors.py",
    "Tools": "agentcircuit/risk_payment/tools/registry.py",
    "Tool config": "agentcircuit/risk_payment/tools/tools.toml",
    "Report validation": "agentcircuit/risk_payment/reports.py",
    "Shared memory (Cognee)": "agentcircuit/shared/memory.py",
}


def build_scenarios() -> dict:
    return {"scenarios": SCENARIOS}


def build_code(name: str) -> dict:
    """Read-only source for the Code panel. Only the fixed allow-list above, never a request path."""
    if not name:
        return {"files": list(CODE_FILES)}
    rel = CODE_FILES.get(name)
    if rel is None:
        return {"error": "unknown file"}
    try:
        text = (ROOT / rel).read_text(encoding="utf-8")
    except OSError:
        return {"error": "file not readable"}
    return {"name": name, "path": rel, "code": text, "lines": text.count("\n") + 1}


def build_memory(path: Path) -> dict:
    """Read-only view of what shared memory (Cognee) holds for the shown run."""
    from agentcircuit.shared import memory

    st = memory.status()
    mem = memory.get_memory()
    if mem is None or not mongo_configured():
        return {"status": st, "view": None}
    try:
        run = resolve_run(path)
        return {"status": st, "run_id": run, "view": mem.view(run)}
    except Exception as exc:
        return {"status": st, "view": None, "error": "memory read failed: " + type(exc).__name__}


def do_memory_search(path: Path, body: dict) -> dict:
    """Ask memory a question. Admin only because each search calls the model."""
    from agentcircuit.shared import memory

    q = str(body.get("query", "")).strip()
    if not 0 < len(q) <= 300:
        return {"ok": False, "error": "query must be 1-300 characters"}
    mem = memory.get_memory()
    if mem is None:
        return {"ok": False, "error": "shared memory is off: " + str(memory.status().get("reason"))}
    try:
        return {"ok": True, "results": mem.search(resolve_run(path), q, top_k=5)}
    except Exception as exc:
        return {"ok": False, "error": "memory search failed: " + type(exc).__name__}


def load_events(path: Path) -> list:
    """Audit events for the shown run, read-only from MongoDB sim_event_log when configured
    (the live data), else from the local JSONL log."""
    if mongo_configured():
        db = get_mongo_repo()._db
        run = resolve_run(path)
        return [{k: v for k, v in e.items() if k != "_id"}
                for e in db["sim_event_log"].find({"run_id": run})]
    return list(read_events(path))


def resolve_run(path: Path) -> str:
    """Pick the run to show (read-only): AGENTCIRCUIT_RUN_ID, else the kept demo run if it
    still exists in the database, else the run with the highest version in simulation_runs."""
    db = get_mongo_repo()._db
    wanted = os.environ.get("AGENTCIRCUIT_RUN_ID", "")
    if wanted:
        return wanted
    pointer = Path(str(path) + ".run.json")
    try:
        kept = json.loads(pointer.read_text())["run_id"]
        if db["simulation_runs"].find_one({"_id": kept}):
            return kept
    except (OSError, ValueError, KeyError):
        pass
    latest = db["simulation_runs"].find_one(sort=[("version", -1)])
    if not latest:
        raise ValueError("no runs in " + db.name)
    return latest["_id"]


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AgentCircuit risk demo</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --ink:#1c2430; --mute:#667085; --line:#e4e7ec;
          --ok:#067647; --okbg:#ecfdf3; --bad:#b42318; --badbg:#fef3f2; --hold:#b54708; --holdbg:#fffaeb; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#14181f; --card:#1c2230; --ink:#e8ecf3; --mute:#9aa4b5; --line:#2b3345;
            --ok:#6ce9a6; --okbg:#10291d; --bad:#fda29b; --badbg:#2e1513; --hold:#fec84b; --holdbg:#2b2110; } }
  * { box-sizing:border-box }
  body { margin:0; font:14px/1.45 system-ui,sans-serif; background:var(--bg); color:var(--ink) }
  header { display:flex; flex-wrap:wrap; gap:8px 12px; align-items:center; padding:12px 20px; border-bottom:1px solid var(--line);
           background:var(--card); position:sticky; top:0; z-index:10 }
  h1 { font-size:16px; margin:0; flex:1 1 180px }
  button { font:inherit; padding:7px 14px; border-radius:8px; border:1px solid var(--line);
           background:var(--ink); color:var(--card); cursor:pointer }
  button.ghost { background:transparent; color:var(--ink) }
  button:disabled { opacity:.5; cursor:wait }
  main { max-width:1100px; margin:0 auto; padding:18px 20px 40px; display:grid; gap:16px; grid-template-columns:minmax(0,1fr) }
  .card { min-width:0; overflow-x:auto; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px }
  .card h2 { font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--mute); margin:0 0 10px }
  .checks { display:flex; flex-wrap:wrap; gap:8px }
  .pill { padding:4px 10px; border-radius:999px; font-size:13px; border:1px solid transparent }
  .pass { color:var(--ok); background:var(--okbg) } .fail { color:var(--bad); background:var(--badbg) }
  .stats { display:flex; gap:10px; flex-wrap:wrap }
  .stat { flex:1; min-width:120px; padding:10px 12px; border:1px solid var(--line); border-radius:10px }
  .stat b { display:block; font-size:22px }
  table { width:100%; border-collapse:collapse }
  th { text-align:left; color:var(--mute); font-weight:500; font-size:12px; padding:6px 8px; border-bottom:1px solid var(--line) }
  td { padding:8px; border-bottom:1px solid var(--line); vertical-align:top }
  tr.row { cursor:pointer } tr.row:hover td { background:var(--bg) } tr.sel td { background:var(--bg) }
  .tag { padding:2px 8px; border-radius:6px; font-size:12px; font-weight:600 }
  .APPROVED { color:var(--ok); background:var(--okbg) } .REJECTED { color:var(--bad); background:var(--badbg) }
  .HELD { color:var(--hold); background:var(--holdbg) }
  .mono { font-family:ui-monospace,monospace; font-size:12px } .mute { color:var(--mute) }
  .num { text-align:right; font-variant-numeric:tabular-nums }
  .trace li { margin:0 0 6px } .trace { padding-left:18px; margin:0 }
  .empty { color:var(--mute); padding:18px 0; text-align:center }
  #msg { color:var(--mute); font-size:13px }
  [hidden] { display:none !important }
  nav { display:flex; flex-wrap:wrap; gap:6px }
  .colls { display:flex; flex-wrap:wrap; gap:6px; margin:10px 0 }
  button.coll { background:transparent; color:var(--ink); padding:4px 10px; font-size:13px }
  button.coll.on { background:var(--ink); color:var(--card) }
  pre.code { background:#0f1720; color:#e6edf3; padding:12px; border-radius:8px; overflow:auto; max-height:70vh; font:12px/1.5 ui-monospace,Menlo,monospace; tab-size:4 }
  .formrow { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:8px }
  .formrow input, .formrow select { max-width:100%; min-width:0; padding:7px 9px; font:inherit; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--ink) }
  img, pre, table { max-width:100% }
  td, th { overflow-wrap:anywhere }
  td.expand { background:var(--bg); padding:10px 14px; border-left:3px solid var(--ink) }
  .invdetail > * { margin:6px 0 }
  tr.row { cursor:pointer }
  textarea { width:100%; min-height:90px; resize:vertical; font:inherit; padding:9px 10px;
             color:var(--ink); background:var(--bg); border:1px solid var(--line); border-radius:8px }
  @media (max-width:720px) {
    header { padding:10px 12px }
    nav { order:3; width:100%; overflow-x:auto; flex-wrap:nowrap; padding-bottom:2px }
    nav button { flex:0 0 auto }
    main { padding:12px 12px 32px; gap:12px }
    .card { padding:12px }
    .formrow { flex-direction:column; align-items:stretch }
    .formrow input, .formrow select, .formrow button { width:100% }
    .stat { min-width:calc(50% - 10px) }
    table { font-size:12px }
    pre.code { max-height:60vh; font-size:11px }
  }
</style></head>
<body>
<header>
  <h1>AgentCircuit risk demo</h1>
  <nav><button id="tab-pay">Payments</button><button class="ghost" id="tab-inv">Investigations</button><button class="ghost" id="tab-mem">Memory</button><button class="ghost" id="tab-code">Code</button><button class="ghost" id="tab-db">Database</button></nav>
  <span id="msg"></span>
  <button class="ghost" id="refresh">Refresh</button>
</header>
<main id="view-pay">
  <section class="card"><h2>Checks recomputed from the log</h2><div class="checks" id="checks"></div></section>
  <section class="card"><h2>Overview</h2><div class="stats" id="stats"></div></section>
  <section class="card"><h2>Payments (click one for its trace)</h2><div id="txs"></div></section>
  <section class="card"><h2>Trace</h2><div id="trace" class="empty">Select a payment.</div></section>
</main>
<main id="view-inv" hidden>
  <section class="card"><h2>New analysis (admin)</h2>
    <div class="formrow"><select id="ascen" title="Pre-built scenario"><option value="">Scenario (optional)...</option></select>
      <span class="mute">fills the form; pick an engine and press Analyze</span></div>
    <div class="formrow">
      <select id="akind" title="What to analyze">
        <option value="payment">A payment</option><option value="account">An account</option>
        <option value="question">A question</option><option value="run">The whole run</option></select>
      <input id="atarget" placeholder="payment or account id" style="flex:1 1 200px">
      <select id="amodel" title="Investigation engine"><option value="dspy">DSPy ReAct (OpenAI, live)</option><option value="deepseek">LangGraph (OpenAI, live)</option><option value="mock">LangGraph + mock (offline)</option></select>
      <input id="atoken" type="password" placeholder="admin token" style="flex:0 1 150px" autocomplete="off">
      <button id="analyze">Analyze</button><span class="mute" id="amsg"></span>
    </div>
    <textarea id="description" maxlength="2000" placeholder="Describe what happened, what worries you, or ask a question. This is untrusted context: the investigator verifies every claim with tools. Analysis only reads and reports; it never changes a payment or account."></textarea>
  </section>
  <section class="card"><h2>Investigations</h2><div id="invs" class="empty">Loading...</div></section>
</main>
<main id="view-code" hidden>
  <section class="card"><h2>Code (read-only)</h2>
    <div class="formrow"><select id="codefile"></select><span class="mute" id="codemeta"></span></div>
    <pre id="codeview" class="code">Loading...</pre>
  </section>
</main>
<main id="view-mem" hidden>
  <section class="card"><h2>Shared memory (Cognee)</h2>
    <div id="memstat" class="mute"></div>
    <div class="formrow"><input id="memq" placeholder="Ask memory, e.g. which payments were held?" style="flex:1 1 260px">
      <button id="memgo">Search</button><span class="mute">needs the admin token (uses the model)</span></div>
    <div id="memres"></div>
  </section>
  <section class="card"><h2>What memory holds for this run (read-only)</h2><div id="memview" class="empty">Loading...</div></section>
</main>
<main id="view-db" hidden>
  <section class="card"><h2>Database (read-only)</h2><div id="dbview" class="empty">Loading...</div></section>
</main>
<script>
const $ = id => document.getElementById(id);
const money = c => c == null ? "" : "$" + (c / 100).toLocaleString(undefined, {minimumFractionDigits: 2});
function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k === "class" ? e.className = v : e[k] = v;
  for (const k of kids) e.append(k);
  return e;
}
let selected = null;
$("atoken").value = sessionStorage.getItem("adm") || "";
async function adminPost(url, body) {
  sessionStorage.setItem("adm", $("atoken").value);
  const r = await fetch(url, {method: "POST", headers: {"X-Admin-Token": $("atoken").value, "Content-Type": "application/json"}, body: JSON.stringify(body)});
  return r.json();
}
fetch("/api/scenarios").then(r => r.json()).then(d => {
  window.SCEN = d.scenarios;
  d.scenarios.forEach((x, n) => $("ascen").append(el("option", {value: String(n), textContent: x.name})));
});
$("ascen").onchange = () => {
  const x = (window.SCEN || [])[+$("ascen").value]; if (!$("ascen").value || !x) return;
  $("akind").value = x.kind; $("atarget").value = x.target; $("description").value = x.description; $("akind").onchange();
};
$("akind").onchange = () => { const k = $("akind").value; $("atarget").disabled = !(k === "payment" || k === "account"); };
$("analyze").onclick = async () => {
  $("analyze").disabled = true; $("amsg").textContent = "Analyzing...";
  try {
    const j = await adminPost("/api/analyze", {kind: $("akind").value, target: $("atarget").value.trim(),
      model: $("amodel").value, description: $("description").value.trim()});
    $("amsg").textContent = j.ok ? "Done: " + (j.recommendation || j.status) : "Failed: " + j.error;
    if (j.ok) await loadInvestigations();
  } finally { $("analyze").disabled = false; }
};
async function act(action, target, investigation_id) {
  const reason = prompt("Reason for this " + action.replace("_", " ") + " (required, recorded in the audit log):");
  if (!reason) return;
  const j = await adminPost("/api/action", {action, target, reason, investigation_id});
  alert(j.ok ? "Done: " + j.result : "Failed: " + j.error);
  await loadInvestigations(); await loadDb();
}

async function load() {
  const res = await fetch("/api/state"); const s = await res.json();
  $("checks").replaceChildren(...(s.checks.length ? s.checks.map(c =>
    el("span", {class: "pill " + (c.ok ? "pass" : "fail"), textContent: (c.ok ? "PASS  " : "FAIL  ") + c.name}))
    : [el("span", {class: "mute", textContent: "No events in the database for this run."})]));
  $("stats").replaceChildren(...s.stats.map(x =>
    el("div", {class: "stat"}, el("b", {textContent: x.value}), el("span", {class: "mute", textContent: x.label}))));
  if (!s.transactions.length) { $("txs").replaceChildren(el("div", {class: "empty", textContent: "No payments recorded."})); return; }
  const head = el("tr", {}, ...["Payment", "From", "To", "Amount", "Outcome", "Rule", "Why"].map(h =>
    el("th", {textContent: h, className: h === "Amount" ? "num" : ""})));
  const rows = s.transactions.map(t => {
    const tr = el("tr", {class: "row" + (t.id === selected ? " sel" : "")},
      el("td", {class: "mono", textContent: t.id.slice(0, 12)}),
      el("td", {textContent: t.sender}), el("td", {textContent: t.receiver}),
      el("td", {class: "num", textContent: money(t.amount_cents)}),
      el("td", {}, el("span", {class: "tag " + t.final, textContent: t.final}),
         t.final !== t.initial ? el("span", {class: "mute", textContent: "  (was " + t.initial + ")"}) : ""),
      el("td", {class: "mono", textContent: t.rule || ""}),
      el("td", {class: "mute", textContent: t.reasons.join(", ")}));
    tr.onclick = () => { selected = t.id; load(); showTrace(t.id); };
    return tr;
  });
  $("txs").replaceChildren(el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows)));
  if (selected) showTrace(selected);
  loadInvestigations();
}

async function loadInvestigations() {
  const res = await fetch("/api/investigations"); const d = await res.json();
  if (d.error) { $("invs").className = "empty"; $("invs").textContent = d.error; return; }
  if (!d.count) { $("invs").className = "empty"; $("invs").textContent = "No investigations for this run."; return; }
  $("invs").className = "";
  const banner = el("div", {class: "mute", textContent: d.live
    ? "LIVE from MongoDB database " + d.database + " | run " + d.run_id + " | read-only"
    : "From the audit log (in-memory run)"});
  const detail = d.investigations.map(i => { const x = el("div", {class: "invdetail"},
    el("b", {textContent: (i.kind === "ADMIN_ANALYSIS" ? "[admin " + i.target_kind + "] " : "") + (i.transaction_id || "").slice(0, 18) + ": " + (i.recommendation || i.status || "") + " | " + i.evidence.length + " evidence"}),
    el("p", {textContent: i.summary || ("No report. " + (i.stop_reason || ""))}),
    i.description ? el("p", {class: "mute", textContent: "Admin description: " + i.description}) : "",
    el("p", {class: "mute", textContent: "Engine: " + (i.engine || i.model || "?") + (i.opened_at ? " | " + i.opened_at.slice(11, 19) + " -> " + (i.closed_at || "").slice(11, 19) : "") + " | status " + (i.status || "")}),
    i.prompt ? el("details", {}, el("summary", {textContent: "1. Program: instructions the model ran with"}),
      el("pre", {class: "code", textContent: i.prompt})) : "",
    i.context ? el("details", {}, el("summary", {textContent: "2. Input: context passed to the investigator"}),
      el("pre", {class: "code", textContent: JSON.stringify(i.context, null, 2)})) : "",
    i.steps && i.steps.length ? el("div", {}, el("h3", {textContent: "3. Step by step (" + (i.model || "") + ", " + i.steps.length + " steps)"}),
      el("ol", {}, ...i.steps.map(s => el("li", {},
        el("div", {textContent: (s.correction ? "[correction] " : "") + "Thought: " + s.thought}),
        el("div", {class: "mono", textContent: "Action: " + s.tool + "(" + JSON.stringify(s.args) + ")"}),
        el("div", {class: "mono mute", textContent: "Observation: " + s.observation}))))) : "",
    i.kind === "ADMIN_ANALYSIS" && i.target_kind === "payment" ? el("button", {class: "ghost", textContent: "Reject held payment", onclick: () => act("reject_payment", i.target_id, i.investigation_id)}) : "",
    i.kind === "ADMIN_ANALYSIS" && i.target_kind === "account" ? el("button", {class: "ghost", textContent: "Restrict account", onclick: () => act("restrict_account", i.target_id, i.investigation_id)}) : "",
    el("ul", {}, ...(i.findings || []).map(f => el("li", {textContent: f.pattern + ": " + (f.statement || "") + "  [" + f.policy_ids.join(", ") + "]"}))),
    i.validation_errors.length ? el("p", {class: "mute", textContent: "validation errors: " + i.validation_errors.join("; ")}) : "",
    i.report ? el("details", {}, el("summary", {textContent: "4. Output: validated report JSON"}),
      el("pre", {class: "code", textContent: JSON.stringify(i.report, null, 2)})) : "",
    i.report_raw && !i.summary ? el("pre", {class: "code", textContent: "Raw model output (failed validation):\\n" + i.report_raw}) : "",
    invExtras(i)); return x; });
  const head = el("tr", {}, ...["Target", "Tools called", "Report", "Recommendation", "Enforcement", "Verified patterns"].map(h =>
    el("th", {textContent: h})));
  const rows = d.investigations.flatMap((i, n) => {
    const more = el("tr", {hidden: true}, el("td", {colSpan: 6, class: "expand"}, detail[n]));
    const main = el("tr", {class: "row", title: "Click to expand: program, input, steps, output, code and trace",
      onclick: () => { more.hidden = !more.hidden; main.classList.toggle("sel", !more.hidden); mark.textContent = more.hidden ? "\u25B8 " : "\u25BE "; }});
    const mark = el("span", {textContent: "\u25B8 "});
    main.append(
      el("td", {class: "mono"}, mark, (i.kind === "ADMIN_ANALYSIS" ? i.target_kind + ": " : "") + (i.transaction_id || "").slice(0, 18)),
      el("td", {class: "mute", textContent: i.live_tools_note || i.tools.map(t => t.tool + (t.decision === "COMPLETED" ? "" : " (" + t.decision + ")")).join(", ")}),
      el("td", {}, el("span", {class: "tag " + (i.status === "COMPLETE" ? "APPROVED" : ""), textContent: i.status || "NONE"})),
      el("td", {textContent: i.recommendation || ""}),
      el("td", {}, el("span", {class: "tag " + (i.enforcement === "REJECT" ? "REJECTED" : "HELD"), textContent: i.enforcement || ""}),
         el("span", {class: "mute", textContent: "  " + (i.enforcement_reason || "")})),
      el("td", {class: "mono", textContent: (i.verified_patterns || []).join(", ")}));
    return [main, more];
  });
  const hint = el("div", {class: "mute", textContent: "Click a row to expand it in place: 1 Program, 2 Input, 3 Steps, 4 Output, 5 Code, 6 Trace."});
  $("invs").replaceChildren(banner, hint, el("div", {style: "overflow:auto"}, el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows))));
}

// Which source files ran for an investigation: the engine, then what every engine shares.
function invCode(i) {
  const engine = i.model === "dspy" ? "DSPy investigator" : "LangGraph investigator";
  const entry = i.kind === "ADMIN_ANALYSIS" ? "Admin analysis" : "Hold-queue worker";
  return [entry, engine, "Tools", "Tool config", "Report validation"].concat(i.kind === "ADMIN_ANALYSIS" ? [] : ["Detectors"]);
}
function invExtras(i) {
  const codeBox = el("div"), traceBox = el("div");
  const codeSel = el("select", {}, ...invCode(i).map(f => el("option", {value: f, textContent: f})));
  const showCode = async () => {
    const d = await (await fetch("/api/code?file=" + encodeURIComponent(codeSel.value))).json();
    codeBox.replaceChildren(el("div", {class: "mute", textContent: d.error || (d.path + " | " + d.lines + " lines")}),
      el("pre", {class: "code", textContent: d.error ? "" : d.code.split("\\n").map((l, n) => String(n + 1).padStart(4) + "  " + l).join("\\n")}));
  };
  codeSel.onchange = showCode;
  const code = el("details", {}, el("summary", {textContent: "5. Code: the source this investigation ran"}),
    el("div", {class: "formrow"}, codeSel, el("span", {class: "mute", textContent: "read-only"})), codeBox);
  code.ontoggle = () => { if (code.open && !codeBox.childNodes.length) showCode(); };
  const trace = el("details", {}, el("summary", {textContent: "6. Trace: audit events for " + i.investigation_id}), traceBox);
  trace.ontoggle = async () => {
    if (!trace.open || traceBox.childNodes.length) return;
    traceBox.textContent = "Loading...";
    const t = await (await fetch("/api/inv_trace?id=" + encodeURIComponent(i.investigation_id))).json();
    if (t.error || !t.events.length) { traceBox.replaceChildren(el("div", {class: "mute", textContent: t.error || "No trace events recorded for this investigation (analyses before this change did not keep one)."})); return; }
    traceBox.replaceChildren(el("div", {class: "mute", textContent: t.events.length + " events | source: " + t.source}),
      el("div", {style: "overflow:auto"}, el("table", {},
        el("thead", {}, el("tr", {}, ...["+ms", "Event", "Component", "Decision", "Reason", "Details"].map(h => el("th", {textContent: h})))),
        el("tbody", {}, ...t.events.map(e => el("tr", {},
          el("td", {class: "num mono", textContent: e.t_ms == null ? "" : String(e.t_ms)}),
          el("td", {class: "mono", textContent: e.event_type}),
          el("td", {class: "mute", textContent: e.component || ""}),
          el("td", {}, el("span", {class: "tag " + (["APPROVED","REJECTED","HELD"].includes(e.decision) ? e.decision : ""), textContent: e.decision || ""})),
          el("td", {class: "mute", textContent: (e.reason_code || "") + (e.reason ? ": " + e.reason : "")}),
          el("td", {class: "mono", textContent: JSON.stringify(e.data || {})})))))));
  };
  return el("div", {}, code, trace);
}

async function showTrace(id) {
  const res = await fetch("/api/trace?transaction_id=" + encodeURIComponent(id)); const t = await res.json();
  $("trace").className = "";
  $("trace").replaceChildren(el("ol", {class: "trace"}, ...t.events.map(e =>
    el("li", {}, el("b", {textContent: e.event_type}), "  ",
       el("span", {class: "tag " + (["APPROVED","REJECTED","HELD"].includes(e.decision) ? e.decision : ""), textContent: e.decision}),
       el("span", {class: "mute", textContent: "  " + e.reason_code + (e.rule_id ? "  " + e.rule_id : "") +
         (e.attempt ? "  attempt " + e.attempt : "") + (e.reason ? " : " + e.reason : "")})))));
}

let dbData = null, dbColl = null;
const cell = v => v === null || v === undefined ? "" : (typeof v === "object" ? JSON.stringify(v) : String(v));

async function loadDb() {
  const res = await fetch("/api/db"); dbData = await res.json(); renderDb();
}

function renderDb() {
  const box = $("dbview");
  if (!dbData || !dbData.exists) {
    box.className = "empty";
    box.replaceChildren(dbData && dbData.error ? dbData.error : "No database data for this run."); return;
  }
  box.className = "";
  const names = Object.keys(dbData.collections);
  if (!dbColl || !names.includes(dbColl)) dbColl = names[0];
  const buttons = names.map(n => {
    const b = el("button", {class: "coll" + (n === dbColl ? " on" : ""), textContent: n + " (" + dbData.collections[n].length + ")"});
    b.onclick = () => { dbColl = n; renderDb(); };
    return b;
  });
  const docs = dbData.collections[dbColl] || [];
  const cols = [];
  for (const d of docs) for (const k of Object.keys(d)) if (!cols.includes(k)) cols.push(k);
  const head = el("tr", {}, ...cols.map(c => el("th", {textContent: c})));
  const rows = docs.map(d => el("tr", {}, ...cols.map(c => {
    const t = cell(d[c]);
    return el("td", {class: "mono", textContent: t.length > 90 ? t.slice(0, 90) + "..." : t, title: t});
  })));
  const source = dbData.live
    ? "LIVE from MongoDB database " + dbData.database + " | run " + dbData.run_id + " | read-only"
    : "IN-MEMORY snapshot (not MongoDB) | run " + dbData.run_id + " | taken when the demo finished";
  box.replaceChildren(
    el("div", {class: "mute", textContent: source}),
    el("div", {class: "colls"}, ...buttons),
    el("div", {style: "overflow:auto"}, el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows))));
}

let memTimer = null;
async function loadMemory() {
  const d = await (await fetch("/api/memory")).json();
  const s = d.status || {};
  $("memstat").textContent = s.enabled
    ? "ON | written " + s.written + " | queued " + s.queued + " | failed " + s.failed + (s.last_error ? " (" + s.last_error + ")" : "") + " | dropped " + s.dropped
    : "OFF: " + (s.reason || "");
  const box = $("memview");
  if (d.error || !d.view) { box.className = "empty"; box.textContent = d.error || "Nothing to show."; return; }
  const v = d.view; box.className = "";
  const nodeRows = v.nodes.map(n => el("tr", {}, el("td", {textContent: n.type}), el("td", {class: "mono", textContent: n.name}),
    el("td", {class: "mono", textContent: n.text.length > 160 ? n.text.slice(0, 160) + "..." : n.text, title: n.text})));
  const edgeRows = v.edges.map(e => el("tr", {}, el("td", {class: "mono", textContent: e.from}), el("td", {textContent: e.relation}), el("td", {class: "mono", textContent: e.to})));
  box.replaceChildren(
    el("div", {class: "mute", textContent: "run " + d.run_id + " | " + v.chunks + " text chunks | " + v.node_count + " nodes | " + v.edge_count + " relationships"}),
    el("h3", {textContent: "Nodes"}),
    el("div", {style: "overflow:auto"}, el("table", {}, el("thead", {}, el("tr", {}, ...["Type", "Name", "Text"].map(h => el("th", {textContent: h})))), el("tbody", {}, ...nodeRows))),
    el("h3", {textContent: "Relationships"}),
    el("div", {style: "overflow:auto"}, el("table", {}, el("thead", {}, el("tr", {}, ...["From", "Relation", "To"].map(h => el("th", {textContent: h})))), el("tbody", {}, ...edgeRows))));
}
$("memgo").onclick = async () => {
  $("memgo").disabled = true; $("memres").textContent = "Searching...";
  try {
    const j = await adminPost("/api/memory/search", {query: $("memq").value});
    $("memres").replaceChildren(...(j.ok ? (j.results.length ? j.results.map(r => el("p", {textContent: r})) : [el("p", {class: "mute", textContent: "No results."})])
      : [el("p", {class: "mute", textContent: "Failed: " + j.error})]));
  } finally { $("memgo").disabled = false; }
};
async function loadCode(name) {
  if (!name) {
    const d = await (await fetch("/api/code")).json();
    $("codefile").replaceChildren(...d.files.map(f => el("option", {value: f, textContent: f})));
    $("codefile").onchange = () => loadCode($("codefile").value);
    name = d.files[0];
  }
  const d = await (await fetch("/api/code?file=" + encodeURIComponent(name))).json();
  $("codemeta").textContent = d.error || (d.path + " | " + d.lines + " lines");
  $("codeview").textContent = d.error ? "" : d.code.split("\\n").map((l, i) => String(i + 1).padStart(4) + "  " + l).join("\\n");
}
const TABS = ["pay", "inv", "mem", "code", "db"];
function tab(name) {
  for (const t of TABS) { $("view-" + t).hidden = t !== name; $("tab-" + t).className = t === name ? "" : "ghost"; }
}
for (const t of TABS) $("tab-" + t).onclick = () => tab(t);
$("refresh").onclick = () => { load(); loadDb(); loadMemory(); };
load(); loadDb(); loadMemory(); loadCode();
</script></body></html>
"""


def build_state(path: Path) -> dict:
    events = load_events(path)
    txs: dict[str, dict] = {}
    for e in events:
        tid = e.get("transaction_id")
        if not tid:
            continue
        if e["event_type"] == "risk.decision":
            data = e.get("data", {})
            txs[tid] = {
                "id": tid, "sender": e.get("sender_id"), "receiver": e.get("receiver_id"),
                "amount_cents": e.get("amount_cents"), "initial": e["decision"], "final": e["decision"],
                "rule": e.get("rule_id"), "reasons": data.get("reason_codes", []), "at": e["recorded_at_ns"],
            }
        elif e["event_type"] == "risk.resolution" and tid in txs:
            txs[tid].update(final=e["decision"], rule=e.get("rule_id") or txs[tid]["rule"])
    rows = sorted(txs.values(), key=lambda t: t["at"])

    terminal: dict[str, int] = {}
    for e in events:
        if e.get("terminal"):
            terminal[e["transaction_id"]] = terminal.get(e["transaction_id"], 0) + 1
    received = {e["transaction_id"] for e in events if e["event_type"] == "transaction.received"}
    decided = {e["transaction_id"] for e in events if e["event_type"] == "risk.decision"}
    held_ids = {t["id"] for t in rows if t["initial"] == "HELD"}
    transfers = {e["transaction_id"] for e in events if e["event_type"] == "ledger.transfer"}
    checks = [] if not events else [
        {"name": "each transaction has at most one final decision", "ok": all(v == 1 for v in terminal.values())},
        {"name": "every received transaction got a decision", "ok": received == decided},
        {"name": "held payments moved no money", "ok": not (held_ids & transfers)},
        {"name": "no held payment was ever approved", "ok": not any(t["final"] == "APPROVED" for t in rows if t["id"] in held_ids)},
    ]
    count = lambda s: sum(1 for t in rows if t["final"] == s)  # noqa: E731
    stats = [
        {"label": "payments", "value": len(rows)}, {"label": "approved", "value": count("APPROVED")},
        {"label": "rejected", "value": count("REJECTED")}, {"label": "held", "value": count("HELD")},
        {"label": "audit events", "value": len(events)},
    ]
    return {"checks": checks, "stats": stats, "transactions": rows}


def build_investigation_trace(path: Path, investigation_id: str) -> dict:
    """Audit trace of one investigation (read-only). Admin analyses store their own trace;
    worker investigations are read from the run's event log by investigation id."""
    from agentcircuit.risk_payment.analysis import trace_event

    if not investigation_id or len(investigation_id) > 80:
        return {"error": "bad investigation id", "events": []}
    events: list = []
    source = "event log"
    if mongo_configured():
        try:
            run = resolve_run(path)
            db = get_mongo_repo()._db
            doc = db["investigations"].find_one({"simulation_run_id": run, "record_id": investigation_id})
            if doc and doc["data"].get("trace"):
                events, source = doc["data"]["trace"], "stored with the analysis"
            else:
                events = [trace_event(e) for e in db["sim_event_log"].find(
                    {"run_id": run, "investigation_id": investigation_id}, {"_id": 0}).limit(500)]
        except Exception as exc:
            return {"error": "live MongoDB read failed: " + type(exc).__name__, "events": []}
    else:
        events = [trace_event(e) for e in load_events(path) if e.get("investigation_id") == investigation_id]
    events.sort(key=lambda e: e.get("recorded_at_ns") or 0)
    t0 = events[0].get("recorded_at_ns") if events and events[0].get("recorded_at_ns") else None
    for e in events:
        ns = e.get("recorded_at_ns")
        e["t_ms"] = round((ns - t0) / 1e6) if t0 and ns else None
    return {"investigation_id": investigation_id, "source": source, "events": events}


def build_trace(path: Path, transaction_id: str) -> dict:
    events = [e for e in load_events(path) if e.get("transaction_id") == transaction_id]
    events.sort(key=lambda e: (e["recorded_at_ns"], e["pid"], e["seq"]))
    keep = ("event_type", "decision", "reason_code", "reason", "rule_id", "attempt")
    return {"events": [{k: e.get(k) for k in keep} for e in events]}


def build_db(path: Path) -> dict:
    """Live read of the kept demo run from MongoDB when available, else the snapshot."""
    if mongo_configured():
        try:
            run = resolve_run(path)
            repo = get_mongo_repo()
            from agentcircuit.shared.repository import COLLECTIONS

            cols = {}
            for coll in sorted(COLLECTIONS):
                rows = [r["data"] for r in repo._db[coll].find({"simulation_run_id": run}).limit(500)]
                if rows:
                    cols[coll] = rows
            return {"exists": True, "live": True, "backend": "mongodb", "run_id": run,
                    "database": repo._db.name, "collections": cols}
        except Exception as exc:  # report, never fall back silently to a different source
            return {"exists": False, "live": True, "collections": {},
                    "error": "live MongoDB read failed: " + (getattr(exc, "code", None) or type(exc).__name__)}
    snap = Path(str(path) + ".db.json")
    try:
        data = json.loads(snap.read_text())
    except (OSError, json.JSONDecodeError):
        return {"exists": False, "collections": {}}
    data["exists"] = True
    data["live"] = False
    return data


def build_investigations_db(path: Path) -> Optional[dict]:
    """Live read of the kept demo run's investigations and evidence from MongoDB (read-only)."""
    if not mongo_configured():
        return None
    try:
        run = resolve_run(path)
        db = get_mongo_repo()._db
        evidence = {d["data"]["evidence_id"]: d["data"]
                    for d in db["evidence"].find({"simulation_run_id": run}).limit(500)}
        rows = []
        for d in db["investigations"].find({"simulation_run_id": run}).limit(100):
            inv = d["data"]
            report = inv.get("report") or {}
            enf = inv.get("enforcement") or {}
            ev_ids = sorted(e for e, v in evidence.items() if v.get("investigation_id") == inv["investigation_id"])
            rows.append({
                "investigation_id": inv["investigation_id"],
                "transaction_id": inv.get("payment_id") or inv.get("target_id") or inv.get("target_kind", ""),
                "steps": inv.get("steps", []), "model": inv.get("model", ""),
                "kind": inv.get("kind", "HELD_PAYMENT"), "target_kind": inv.get("target_kind", "payment"),
                "target_id": inv.get("target_id") or inv.get("payment_id", ""), "description": inv.get("description", ""),
                "status": inv.get("status"), "recommendation": report.get("recommendation"),
                "summary": report.get("summary"), "findings": report.get("findings", []),
                "validation_errors": inv.get("validation_errors", []), "stop_reason": inv.get("stop_reason", ""),
                "report_raw": str(inv.get("report_raw") or "")[:1500],
                "context": inv.get("context"), "prompt": inv.get("prompt", ""), "engine": inv.get("engine", ""),
                "report": inv.get("report"), "opened_at": inv.get("opened_at"), "closed_at": inv.get("closed_at"),
                "enforcement": enf.get("action"), "enforcement_reason": enf.get("reason"),
                "verified_patterns": enf.get("verified_patterns", []),
                "evidence": [{"id": e, "source": evidence[e].get("source"), "status": evidence[e].get("status"),
                              "pattern": evidence[e].get("pattern"), "summary": evidence[e].get("summary")}
                             for e in ev_ids],
                "tools": [],
                "live_tools_note": ", ".join(sorted({e.split("-")[3] if e.count("-") > 3 else e for e in ev_ids})),
            })
        return {"investigations": rows, "count": len(rows), "live": True, "database": db.name, "run_id": run}
    except Exception as exc:  # report, never fall back silently to a different source
        return {"investigations": [], "count": 0, "live": True,
                "error": "live MongoDB read failed: " + (getattr(exc, "code", None) or type(exc).__name__)}


def build_investigations(path: Path) -> dict:
    live = build_investigations_db(path)
    if live is not None:
        return live
    return build_investigations_log(path)


def build_investigations_log(path: Path) -> dict:
    """Investigations from the audit log: tool calls, the report, and the enforcement outcome.

    Read-only. Investigation rows come from the same log the Payments tab uses, so
    nothing here calls the model or the pipeline."""
    by_inv: dict[str, dict] = {}
    for e in sorted(load_events(path), key=lambda e: (e["recorded_at_ns"], e["pid"], e["seq"])):
        inv_id = e.get("investigation_id")
        if not inv_id:
            continue
        row = by_inv.setdefault(inv_id, {"investigation_id": inv_id, "transaction_id": e.get("transaction_id"),
                                         "tools": [], "evidence_ids": [], "status": None, "recommendation": None,
                                         "stop_reason": None, "enforcement": None, "verified_patterns": []})
        t = e["event_type"]
        data = e.get("data", {})
        if t == "investigation.tool":
            row["tools"].append({"tool": data.get("tool"), "decision": e["decision"],
                                 "reason_code": e["reason_code"], "evidence_ids": data.get("evidence_ids", [])})
            row["evidence_ids"] += [i for i in data.get("evidence_ids", []) if i not in row["evidence_ids"]]
        elif t == "investigation.report":
            row["status"] = "COMPLETE" if e["decision"] == "INVESTIGATION_COMPLETE" else "INCOMPLETE"
            row["recommendation"] = data.get("recommendation")
            row["stop_reason"] = data.get("stop_reason")
        elif t == "enforcement.decision":
            row["enforcement"] = e["decision"]
            row["verified_patterns"] = data.get("verified_patterns", [])
            row["enforcement_reason"] = e.get("reason")
    rows = list(by_inv.values())
    return {"investigations": rows, "count": len(rows)}


class Handler(BaseHTTPRequestHandler):
    log_path = LOG

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: dict, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        from urllib.parse import parse_qs, urlparse

        url = urlparse(self.path)
        if url.path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif url.path == "/api/state":
            self._json(build_state(self.log_path))
        elif url.path == "/api/code":
            self._json(build_code(parse_qs(url.query).get("file", [""])[0]))
        elif url.path == "/api/scenarios":
            self._json(build_scenarios())
        elif url.path == "/api/memory":
            self._json(build_memory(self.log_path))
        elif url.path == "/api/db":
            self._json(build_db(self.log_path))
        elif url.path == "/api/investigations":
            self._json(build_investigations(self.log_path))
        elif url.path == "/api/inv_trace":
            self._json(build_investigation_trace(self.log_path, parse_qs(url.query).get("id", [""])[0]))
        elif url.path == "/api/trace":
            tid = parse_qs(url.query).get("transaction_id", [""])[0]
            self._json(build_trace(self.log_path, tid))
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path not in ("/api/analyze", "/api/action", "/api/memory/search"):
            self._json({"error": "not found"}, 404)
            return
        ok, why = admin_ok(self.headers.get("X-Admin-Token", ""))
        if not ok:
            self._json({"ok": False, "error": why}, 403)
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 8192:
                raise ValueError
            body = json.loads(self.rfile.read(n))
            if not isinstance(body, dict):
                raise ValueError
        except (ValueError, json.JSONDecodeError):
            self._json({"ok": False, "error": "bad request body"}, 400)
            return
        with _write_lock:  # one write at a time
            fn = {"/api/analyze": do_analyze, "/api/action": do_action, "/api/memory/search": do_memory_search}[path]
            self._json(fn(self.log_path, body))

    def log_message(self, *args) -> None:  # keep the terminal quiet
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--log", default=str(LOG))
    ap.add_argument("--memory", action="store_true", help="force the in-memory demo even if MongoDB is configured")
    args = ap.parse_args()
    global FORCE_MEMORY
    FORCE_MEMORY = args.memory
    Handler.log_path = Path(args.log)
    from agentcircuit.shared import memory

    memory.get_memory()  # start shared memory (Cognee) so every change from this process is recorded
    print("shared memory:", memory.status())
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"AgentCircuit UI on http://127.0.0.1:{args.port}  (log: {Handler.log_path})  Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
