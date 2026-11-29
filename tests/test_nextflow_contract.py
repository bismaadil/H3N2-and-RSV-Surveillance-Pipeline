from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def load(relpath: str, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_main_includes_existing_subworkflows_and_modules():
    main = (ROOT / "main.nf").read_text(encoding="utf-8")
    refs = re.findall(r"from '\./(?:modules|subworkflows)/([^']+)'", main)
    assert refs
    for ref in refs:
        assert (
            ROOT
            / (
                "modules"
                if ref.endswith(".nf") and (ROOT / "modules" / ref).exists()
                else "subworkflows"
            )
            / ref
        ).is_file()


def test_core_modules_use_consistent_surveillance_container_tags():
    for module_path in (ROOT / "modules").glob("*.nf"):
        source = module_path.read_text(encoding="utf-8")
        for tag in re.findall(r"container '([^']+)'", source):
            assert tag in {
                "h3n2-rsv-surveillance:1.0.0",
                "h3n2-rsv-surveillance-esm:1.0.0",
                "h3n2-rsv-surveillance-esm:1.0.0-cu126",
            }
    assert "FROM h3n2-rsv-surveillance:1.0.0" in (
        ROOT / "Dockerfile.esm"
    ).read_text()


def test_core_pipeline_passes_artifacts_not_whole_project_directories():
    main = (ROOT / "main.nf").read_text(encoding="utf-8")
    assert "DATA_PREPARATION" in main and "MODEL_ANALYSIS" in main
    assert "params.stage in ['all', 'data']" in main
    assert "params.stage == 'fit'" in main
    for path in [
        ROOT / "modules/artifact_data.nf",
        ROOT / "modules/artifact_analysis.nf",
    ]:
        source = path.read_text(encoding="utf-8")
        assert "path project_dir" not in source
        assert "stageAs:" in source
        assert "H3N2_RSV_ROOT" in source


def test_final_report_waits_for_and_stages_ml_outputs():
    main = (ROOT / "main.nf").read_text(encoding="utf-8")
    module = (ROOT / "modules/artifact_analysis.nf").read_text(
        encoding="utf-8"
    )
    analysis = (ROOT / "subworkflows/model_analysis.nf").read_text(
        encoding="utf-8"
    )
    assert "MACHINE_LEARNING_BASELINE.out.results" in analysis
    assert "path ml_results_dir, stageAs: 'ml_baseline_in'" in module
    assert "workspace/results/ml_baseline" in module






def test_legacy_whole_project_modules_are_removed():
    assert not list((ROOT / "modules").glob("stage_*.nf"))


def test_launcher_is_executable_in_source_tree():
    launcher = ROOT / "nextflow"
    assert launcher.exists()
    assert launcher.stat().st_mode & 0o111


def test_fit_smoke_stage_is_wired_without_running_optimisation():
    main = (ROOT / "main.nf").read_text(encoding="utf-8")
    module = (ROOT / "modules/fit_smoke.nf").read_text(encoding="utf-8")

    assert "params.stage == 'fit_smoke'" in main
    assert "FIT_SMOKE(" in main
    assert "data/processed/master_weekly.csv" in main
    assert "data/processed/antigenic_coverage_audit.json" in main
    assert "python /opt/h3n2-rsv/scripts/06_fit_models.py --quick" in module
    assert "quick_smoke_report.json" in module
    assert "memory '3 GB'" in module


def test_m1_audit_plan_only_is_a_complete_no_compute_operation(
    tmp_path, monkeypatch
):
    import importlib.util
    import os

    script = ROOT / "scripts/run_m1_optimality_suite.py"
    spec = importlib.util.spec_from_file_location("m1_suite", script)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    monkeypatch.setenv("H3N2_RSV_ROOT", str(tmp_path))
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "CODE_ROOT", ROOT)
    monkeypatch.setattr(module.sys, "argv", [str(script), "--plan-only"])
    assert module.main() == 0
    assert (tmp_path / "results/global_optimality/audit_plan.json").is_file()
    assert (
        tmp_path
        / "results/logs/m1_optimality_suite/suite_manifest.json"
    ).is_file()


def test_separate_nextflow_stages_consume_published_artifacts_from_same_outdir():
    main = (ROOT / "main.nf").read_text(encoding="utf-8")
    assert "workflowOut.resolve('05_master/workspace/data/processed/master_weekly.csv')" in main
    assert "workflowOut.resolve('01_epidemiology/workspace/data/processed/epi_weekly.csv')" in main
    assert "workflowOut.resolve('04_antigenic/workspace/data/processed/antigenic_coverage_audit.json')" in main
    assert "workflowOut.resolve('09_report/workspace/results')" in main
    assert "Run --stage data with the same --outdir" in main


def test_core_docker_image_contains_assets_required_by_in_container_tests():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    required_copy_lines = [
        "COPY main.nf nextflow.config nextflow ./",
        "COPY modules ./modules",
        "COPY subworkflows ./subworkflows",
        "COPY docs ./docs",
        "COPY scripts ./scripts",
        "COPY src ./src",
        "COPY tests ./tests",
    ]
    for line in required_copy_lines:
        assert line in dockerfile

    # .dockerignore controls the build context and is not copied into Docker images.
    # Validate its rules when this test is running from the source checkout.
    dockerignore_path = ROOT / ".dockerignore"
    if dockerignore_path.is_file():
        dockerignore = dockerignore_path.read_text(encoding="utf-8")
        assert "docs/" not in dockerignore
        assert "main.nf" not in dockerignore
        assert "modules/" not in dockerignore







def test_ml_baseline_has_an_independent_resource_bounded_stage():
    main = (ROOT / "main.nf").read_text(encoding="utf-8")
    module = (ROOT / "modules/artifact_analysis.nf").read_text(encoding="utf-8")

    assert "params.stage == 'ml_baseline'" in main
    assert "MACHINE_LEARNING_BASELINE(Channel.value(mlMaster))" in main
    assert "data/processed/master_weekly.csv" in main

    start = module.index("process MACHINE_LEARNING_BASELINE {")
    end = module.find("\nprocess ", start + 1)
    block = module[start:end if end != -1 else None]

    assert "cpus 1" in block
    assert "memory '3 GB'" in block
    assert "python /opt/h3n2-rsv/scripts/12_ml_baseline.py" in block



def test_online_data_preflight_allows_missing_raw_snapshots_but_offline_does_not(tmp_path):
    import json
    import os
    import subprocess
    import sys
    import yaml

    root = tmp_path / "project"
    (root / "data/reference").mkdir(parents=True)
    (root / "data/raw").mkdir(parents=True)

    (root / "config.yaml").write_text(yaml.safe_dump({
        "project": {"title": "test"},
        "data_sources": {},
        "antigenic": {
            "reference_numbering_verified": False,
            "reference_numbering_verification_evidence": "",
        },
    }))
    (root / "data/reference/h3_ha1_reference.fasta").write_text(
        ">TEST\n" + "A" * 120 + "\n"
    )

    env = os.environ.copy()
    env["H3N2_RSV_ROOT"] = str(root)
    script = ROOT / "scripts/00_validate_inputs.py"
    output = root / "data/processed/input_validation_report.json"

    online = subprocess.run(
        [sys.executable, str(script), "--output", str(output)],
        env=env, capture_output=True, text=True
    )
    assert online.returncode == 0, online.stderr + online.stdout

    report = json.loads(output.read_text())
    assert report["status"] == "passed"
    assert report["acquisition_mode"] == "online"
    assert set(report["missing_source_snapshots"]) == {
        "ecdc", "climate", "genbank"
    }

    offline = subprocess.run(
        [sys.executable, str(script), "--offline", "--output", str(output)],
        env=env, capture_output=True, text=True
    )
    assert offline.returncode != 0
    assert "Offline mode requires all three cached source snapshots" in (
        offline.stderr + offline.stdout
    )


def test_data_preparation_acquires_sources_without_required_raw_path_inputs():
    workflow = (ROOT / "subworkflows/data_preparation.nf").read_text()
    validator = (ROOT / "modules/validate_inputs.nf").read_text()
    data_modules = (ROOT / "modules/artifact_data.nf").read_text()
    config = (ROOT / "nextflow.config").read_text()

    assert "raw_ecdc" not in workflow
    assert "raw_climate" not in workflow
    assert "raw_genbank" not in workflow
    assert "path raw_ecdc" not in validator
    assert "path raw_climate" not in validator
    assert "path raw_genbank" not in validator
    assert "projectRoot" in validator
    assert "erviss_sentinelTestsDetectionsPositivity.csv" in data_modules
    assert "nasa_power_daily_by_city.csv" in data_modules
    assert "ncbi_h3n2_ha_records.gb" in data_modules
    assert "offline = false" in config


def test_final_report_stages_project_config():
    from pathlib import Path

    module_text = Path("modules/artifact_analysis.nf").read_text()
    report_process = module_text.split(
        "process GENERATE_FINAL_REPORT {", 1
    )[1]

    assert "path config_yaml, stageAs: 'config.yaml'" in report_process
    assert "cp config.yaml workspace/config.yaml" in report_process

    workflow_text = Path("subworkflows/model_analysis.nf").read_text()
    call = workflow_text.split("GENERATE_FINAL_REPORT(", 1)[1].lstrip()
    assert call.startswith("config_yaml, epi_weekly")


def test_report_stage_uses_existing_published_outputs():
    from pathlib import Path

    main = Path("main.nf").read_text()

    assert "GENERATE_FINAL_REPORT } from './modules/artifact_analysis.nf'" in main
    assert "params.stage == 'report'" in main
    assert "11_m1_stability/workspace/results" in main
    assert "12_ml_baseline/workspace/results/ml_baseline" in main

    report_route = main.split("params.stage == 'report'", 1)[1]
    report_route = report_route.split(
        "params.stage in ['extensions'", 1
    )[0]

    assert "GENERATE_FINAL_REPORT(" in report_route
    assert "Channel.value(configPath)" in report_route
    assert "Channel.value(reportResultsPath)" in report_route
    assert "Channel.value(mlResultsPath)" in report_route


def test_final_report_stages_antigenic_coverage_audit():
    from pathlib import Path

    module = Path("modules/artifact_analysis.nf").read_text()
    report = module.split("process GENERATE_FINAL_REPORT {", 1)[1]

    assert "path antigenic_audit, stageAs: 'antigenic_coverage_audit.json'" in report
    assert "cp antigenic_coverage_audit.json workspace/data/processed/antigenic_coverage_audit.json" in report

    workflow = Path("subworkflows/model_analysis.nf").read_text()
    assert "antigenic_weekly, antigenic_audit, master_weekly" in workflow

    main = Path("main.nf").read_text()
    route = main.split("params.stage == 'report'", 1)[1]
    route = route.split("params.stage in ['extensions'", 1)[0]

    assert "antigenicAuditPath" in route
    assert "Channel.value(antigenicAuditPath)" in route
