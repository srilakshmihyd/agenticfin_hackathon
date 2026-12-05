"""CLI: python -m agentcircuit.simulator [--policy openrouter|mock] [--max-actions 1000] ...

Reads OPENROUTER_API_KEY from the environment or the nearest .env (current
directory, the repo root, or any parent). Writes to runs/<run_id>/:
  events.jsonl      shared team event log (transaction.sent, ground_truth.label, risk.*, dispute.*)
  sim_events.jsonl  simulator log (every decision, action, payment, dispute)
  summary.json      run summary
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agentcircuit.simulator.engine import SimConfig, Simulation
from agentcircuit.simulator.policies import MockPolicy, OpenRouterPolicy, PolicyFatal
from agentcircuit.simulator.town import START, dollars

DEFAULT_MODEL = "openai/gpt-6-luna"


def load_dotenv(start: Path) -> None:
    """Set variables from the nearest .env file without overriding the environment."""
    for d in [start, *start.parents, Path(__file__).resolve().parents[2], *Path(__file__).resolve().parents[3:]]:
        f = d / ".env"
        if f.is_file():
            for line in f.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.removeprefix("export ").strip()
                os.environ.setdefault(k, v.strip().strip("'\""))
            return


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path.cwd())  # before argparse, so .env values can supply defaults
    ap = argparse.ArgumentParser(prog="python -m agentcircuit.simulator", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=["openrouter", "mock"], default="openrouter")
    ap.add_argument("--model", default=os.environ.get("SIM_MODEL", DEFAULT_MODEL))
    ap.add_argument("--max-actions", type=int, default=1000)
    ap.add_argument("--max-payments", type=int, default=0, help="stop after this many payments (0 = no limit)")
    ap.add_argument("--days", type=int, default=4, help="simulated days from Thursday 06:00 (4 = through Sunday)")
    ap.add_argument("--checkins-per-day", type=int, default=5, help="max times each resident checks in per day")
    ap.add_argument("--purchases-per-day", type=int, default=3, help="everyday retail purchases per honest resident (0 = off)")
    ap.add_argument("--no-auto-pay", action="store_true", help="buyers pay manually after delivery")
    ap.add_argument("--max-llm-calls", type=int, default=3000)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fault-scale", type=float, default=1.0, help="multiply processing-fault rates")
    ap.add_argument("--compromises-per-day", type=float, default=1.0)
    ap.add_argument("--laundering", choices=["obvious", "subtle"], default="obvious",
                    help="obvious: laundering steps minutes apart with round amounts; subtle: hours apart")
    ap.add_argument("--dirty-share", type=float, default=0.22, help="target share of dirty payments")
    ap.add_argument("--first-laundering-after", type=float, default=1.0, help="hours until the first laundering case")
    ap.add_argument("--disputes", choices=["agent", "agent-offline"], default="agent",
                    help="dispute team's agent: live (Qwen + Cognee) or its offline mode")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--reasoning-effort", default="low", help="OpenRouter reasoning effort (low|medium|high); 'none' to omit")
    ap.add_argument("--db", choices=["memory", "mongodb"], default="memory",
                    help="mongodb: risk records in RISK_MONGODB_DATABASE plus sim_* collections")
    ap.add_argument("--mongo-database", default=os.environ.get("SIM_MONGODB_DATABASE", "agentcircuit_sim"),
                    help="database for simulator runs (default agentcircuit_sim; never RISK_MONGODB_DATABASE unless named)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    run_id = args.run_id or f"town-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    if args.policy == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            print("neither OPENROUTER_API_KEY nor OPENAI_API_KEY is set (environment or .env)", file=sys.stderr)
            return 2
        policy = OpenRouterPolicy(model=args.model, api_key=key, concurrency=args.concurrency,
                                  temperature=args.temperature,
                                  reasoning_effort=None if args.reasoning_effort == "none" else args.reasoning_effort)
    else:
        policy = MockPolicy(seed=args.seed)

    end = (START + timedelta(days=args.days - 1)).replace(hour=20, minute=0)
    cfg = SimConfig(run_id=run_id, out_dir=Path(args.out) / run_id, max_actions=args.max_actions,
                    max_payments=args.max_payments, end=end, max_checkins_per_day=args.checkins_per_day,
                    purchases_per_day=args.purchases_per_day, auto_pay_on_delivery=not args.no_auto_pay,
                    max_llm_calls=args.max_llm_calls, seed=args.seed, max_batch=max(args.concurrency, 1),
                    fault_scale=args.fault_scale, compromises_per_day=args.compromises_per_day,
                    verbose=not args.quiet, db=args.db, mongo_database=args.mongo_database,
                    laundering_style=args.laundering, dirty_share=args.dirty_share,
                    first_laundering_h=args.first_laundering_after,
                    disputes=args.disputes)
    try:
        sim = Simulation(cfg, policy)
    except Exception as exc:  # bad URI, standalone server, reused run id; the URI itself is never printed
        print(f"could not start: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if sim.store:
        print(f"MongoDB database {sim.store.database!r}: risk records tagged simulation_run_id={run_id}, "
              "simulator data in sim_runs / sim_events / sim_event_log")
    print(f"run {run_id}: policy={args.policy}{' model=' + args.model if args.policy == 'openrouter' else ''}, "
          f"cap {args.max_actions} actions -> {cfg.out_dir}")
    try:
        summary = asyncio.run(sim.run())
    except PolicyFatal as exc:
        print(f"\nstopped: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted; partial summary written", file=sys.stderr)
        return 130
    print_summary(summary)
    from agentcircuit.simulator.visualize import write as write_viz

    print(f"replay: {write_viz(cfg.out_dir)}")
    return 0


def print_summary(s: dict) -> None:
    p = s["payments"]
    print(f"\n=== {s['run_id']}: {s['stop_reason']} (sim time to {s['sim_time']['end'][:16]}) ===")
    print(f"actions {s['actions']} ({s['failed_actions']} failed): {json.dumps(s['actions_by_type'])}")
    print(f"model calls {s['llm']['calls']}, tokens in/out {s['llm']['prompt_tokens']}/{s['llm']['completion_tokens']}, "
          f"cost ${s['llm']['cost_usd']:.4f}, errors {s['llm']['errors']}, invalid {s['llm']['invalid_json']}")
    print(f"payments {p['total']} {json.dumps(p['by_decision'])}, approved volume {dollars(p['volume_approved_cents'])}")
    print(f"truth x outcome: {json.dumps(p['by_truth_and_outcome'])}")
    print(f"faults {json.dumps(p['faults'])}, compromises {len(s['compromises'])}, "
          f"freezes {[f['agent'] + '(' + f['role'] + ')' for f in s['freezes']]}, unfreezes {[u['agent'] for u in s['unfreezes']]}")
    c = s["crime"]
    print(f"crime: dirty share {c['dirty_share']:.0%}, thefts {len(c['thefts'])}, laundering cases "
          + ", ".join(f"{k['case_id']}({k['payments']} payments {json.dumps(k['by_pattern'])} {json.dumps(k['by_decision'])})"
                      for k in c["cases"]))
    print(f"jobs {json.dumps(s['jobs'])}")
    for d in s["disputes"]:
        print(f"  {d['id']} {'+'.join(d['complainants'])}({d['role']}) {d['type']} valid={d['claim_valid']} -> "
              f"{d['status']} {d['decision'] or ''}: {d['reason']} {d['applied'] or ''}")
    m = s["money"]
    print(f"money: town {dollars(m['start_cents'])} + cash in {dollars(m['cash_brought_in_cents'])} -> "
          f"{dollars(m['end_cents'])}, conserved {m['conserved']}")


if __name__ == "__main__":
    raise SystemExit(main())
