"""Local Python orchestrator for the core staged analysis and optional ML benchmark."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = {
    "epi": ["scripts/01_download_epi_data.py"],
    "climate": ["scripts/02_download_climate.py"],
    "sequences": ["scripts/03_download_sequences.py"],
    "antigenic": ["scripts/04_build_antigenic_features.py"],
    "master": ["scripts/05_build_master.py"],
    "fit": ["scripts/06_fit_models.py"],
    "diagnostics": ["scripts/07_profiles_and_placebo.py"],
    "sensitivity": ["scripts/08_sensitivity_analysis.py"],
    "climate_compare": ["scripts/10_compare_climate_covariates.py"],
    "m1_stability": ["scripts/11_m1_additional_starts.py"],
    "ml_baseline": ["scripts/12_ml_baseline.py"],
    "plots": ["scripts/09_generate_all_plots.py"],
}
ORDER = ["epi", "climate", "sequences", "antigenic", "master", "fit", "diagnostics", "sensitivity", "climate_compare", "m1_stability", "ml_baseline", "plots"]


def run_stage(stage: str, extra: list[str]) -> None:
    for rel in STAGES[stage]:
        command = [sys.executable, str(ROOT / rel), *extra]
        print("\n>>>", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run H3N2 and RSV Surveillance Pipeline stages in order.")
    parser.add_argument("--stage", choices=[*STAGES, "all", "tests"], required=True)
    parser.add_argument("--skip-esm", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Software smoke fit only; never report as final research result.")
    parser.add_argument("--allow-mean-imputation", action="store_true")
    parser.add_argument("--refresh-data", action="store_true", help="Refresh cached ECDC, climate, and NCBI inputs from their live sources.")
    args = parser.parse_args()
    if args.quick and args.stage != "fit":
        parser.error("--quick is only valid with --stage fit; it is a smoke check, not a full analysis.")
    if args.stage == "tests":
        subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=True)
        return
    stages = ORDER if args.stage == "all" else [args.stage]
    for stage in stages:
        extra = []
        if stage in {"epi", "climate", "sequences"} and args.refresh_data: extra.append("--refresh")
        if stage == "antigenic" and args.skip_esm: extra.append("--skip-esm")
        if stage == "fit" and args.quick: extra.append("--quick")
        if stage == "fit" and args.allow_mean_imputation: extra.append("--allow-mean-imputation")
        run_stage(stage, extra)

if __name__ == "__main__": main()
