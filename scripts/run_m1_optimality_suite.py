#!/usr/bin/env python3
"""Manifested runner for the sequential M1 numerical-optimality audit scripts.

Use --plan-only to inspect the exact order. The full suite is compute-intensive and
is intentionally separate from the default scientific analysis workflow.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
SCRIPT_ORDER = [
    "12_m1_global_optimality_audit.py",
    "13_m1_boundary_expansion_audit.py",
    "13_m1_local_refinement.py",
    "14_m1_expanded_beta_bounds.py",
    "15_m1_all_active_bounds_audit.py",
    "16_m1_original_box_global_recheck.py",
    "17_m1_newmode_boundary_expansion.py",
    "18_m1_expand_beta_r_bound.py",
    "19_m1_expand_r0r_bound.py",
    "20_m1_omega_r_bound_expansion.py",
    "21_m1_beta_r_upper_expansion.py",
    "22_m1_r0r_physical_boundary_audit.py",
    "24_m1_stationarity_step_sensitivity.py",
    "26_m1_high_precision_local_refinement.py",
    "27_m1_omega_r_boundary_continuation.py",
    "28_m1_global_optimality_summary_figure.py",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", default=None, help="Optional exact script names to run, in declared order.")
    ap.add_argument("--plan-only", action="store_true", help="Print the suite plan without executing optimisers.")
    ap.add_argument("--timeout-seconds", type=int, default=0, help="Per-script timeout; 0 means no timeout.")
    ap.add_argument("--global-preset", choices=["standard", "reduced"], default="standard")
    args = ap.parse_args()
    selected = SCRIPT_ORDER if args.only is None else [s for s in SCRIPT_ORDER if s in set(args.only)]
    unknown = sorted(set(args.only or []) - set(SCRIPT_ORDER))
    if unknown:
        ap.error(f"Unknown script names: {unknown}")
    missing = [name for name in selected if not (CODE_ROOT / "scripts" / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing M1 audit scripts: {missing}")
    plan = [{"order": i + 1, "script": name} for i, name in enumerate(selected)]
    log_dir = PROJECT_ROOT / "results/logs/m1_optimality_suite"
    log_dir.mkdir(parents=True, exist_ok=True)
    optimality_dir = PROJECT_ROOT / "results/global_optimality"
    optimality_dir.mkdir(parents=True, exist_ok=True)
    if args.plan_only:
        report = {
            "suite": "M1 multi-algorithm numerical optimality audit",
            "project_root": str(PROJECT_ROOT), "plan": plan,
            "completed": False, "plan_only": True,
            "warning": "No optimiser was executed. A finite numerical search does not certify global optimality.",
        }
        (log_dir / "suite_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (optimality_dir / "audit_plan.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    outcomes = []
    env = os.environ.copy()
    env["H3N2_RSV_ROOT"] = str(PROJECT_ROOT)
    for name in selected:
        command = [sys.executable, str(CODE_ROOT / "scripts" / name)]
        if name == "12_m1_global_optimality_audit.py" and args.global_preset == "reduced":
            command += ["--direct-maxfun", "15000", "--direct-maxiter", "1000",
                        "--de-maxiter", "80", "--de-popsize", "8",
                        "--anneal-maxfun", "15000", "--local-starts", "8"]
        log_path = log_dir / (name.replace(".py", ".log"))
        started = datetime.now(timezone.utc).isoformat()
        tick = time.perf_counter()
        try:
            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=CODE_ROOT, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=args.timeout_seconds or None,
                                        check=False, text=True)
            status = "passed" if result.returncode == 0 else "failed"
            code = int(result.returncode)
        except subprocess.TimeoutExpired:
            status, code = "timeout", None
        outcome = {"script": name, "command": command, "started_at_utc": started,
                   "elapsed_seconds": round(time.perf_counter() - tick, 3),
                   "status": status, "return_code": code, "log": str(log_path.relative_to(PROJECT_ROOT))}
        outcomes.append(outcome)
        print(json.dumps(outcome), flush=True)
        if status != "passed":
            break
    report = {"suite": "M1 global/local numerical optimality audit", "plan": plan,
              "outcomes": outcomes, "completed": len(outcomes) == len(selected),
              "warning": "Finite numerical searches are not a mathematical certificate of global optimality."}
    (log_dir / "suite_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
