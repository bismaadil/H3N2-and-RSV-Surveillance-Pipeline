process FIT_MECHANISTIC_MODELS {
    tag '06 mechanistic M0/M1/M2 likelihood fit'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/06_fit", mode: 'copy', overwrite: true
    cpus 2
    memory '8 GB'
    time '72h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path master_weekly, stageAs: 'master_weekly.csv'
    path antigenic_audit, stageAs: 'antigenic_coverage_audit.json'
    path master_audit, stageAs: 'master_data_audit.json'

    output:
    path 'workspace/results', emit: results

    script:
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results
    cp config.yaml workspace/config.yaml
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    cp antigenic_coverage_audit.json workspace/data/processed/antigenic_coverage_audit.json
    cp master_data_audit.json workspace/data/processed/master_data_audit.json
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/06_fit_models.py
    """
}

process PROFILE_AND_PLACEBO_DIAGNOSTICS {
    tag '07 profile likelihood and placebo diagnostics'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/07_diagnostics", mode: 'copy', overwrite: true
    cpus 2
    memory '8 GB'
    time '72h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path master_weekly, stageAs: 'master_weekly.csv'
    path fit_results_dir, stageAs: 'results_in'

    output:
    path 'workspace/results', emit: results

    script:
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results
    cp config.yaml workspace/config.yaml
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    cp -a results_in/. workspace/results/
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/07_profiles_and_placebo.py
    """
}

process FIXED_RATE_SENSITIVITY {
    tag '08 fixed natural-history-rate sensitivity'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/08_sensitivity", mode: 'copy', overwrite: true
    cpus 2
    memory '8 GB'
    time '72h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path master_weekly, stageAs: 'master_weekly.csv'
    path diagnostics_results, stageAs: 'results_in'

    output:
    path 'workspace/results', emit: results

    script:
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results
    cp config.yaml workspace/config.yaml
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    cp -a results_in/. workspace/results/
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/08_sensitivity_analysis.py
    """
}

process CLIMATE_COVARIATE_COMPARISON {
    tag '10 QV2M versus T2M model comparison'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/10_climate_comparison", mode: 'copy', overwrite: true
    cpus 2
    memory '8 GB'
    time '48h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path master_weekly, stageAs: 'master_weekly.csv'
    path sensitivity_results, stageAs: 'results_in'

    output:
    path 'workspace/results', emit: results

    script:
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results
    cp config.yaml workspace/config.yaml
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    cp -a results_in/. workspace/results/
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/10_compare_climate_covariates.py
    """
}

process M1_MULTISTART_STABILITY {
    tag '11 supplemental M1 multi-start stability'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/11_m1_stability", mode: 'copy', overwrite: true
    cpus 2
    memory '8 GB'
    time '48h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path master_weekly, stageAs: 'master_weekly.csv'
    path climate_results, stageAs: 'results_in'

    output:
    path 'workspace/results', emit: results

    script:
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results
    cp config.yaml workspace/config.yaml
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    cp -a results_in/. workspace/results/
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/11_m1_additional_starts.py
    """
}

process MACHINE_LEARNING_BASELINE {
    tag '12 rolling-origin predictive baseline'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/12_ml_baseline", mode: 'copy', overwrite: true
    cpus 1
    memory '3 GB'
    time '12h'

    input:
    path master_weekly, stageAs: 'master_weekly.csv'

    output:
    path 'workspace/results/ml_baseline', emit: results

    script:
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/12_ml_baseline.py
    """
}

process GENERATE_FINAL_REPORT {
    tag '09 figures and provenance bundle'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/09_report", mode: 'copy', overwrite: true
    cpus 2
    memory '8 GB'
    time '24h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path epi_weekly, stageAs: 'epi_weekly.csv'
    path climate_weekly, stageAs: 'climate_weekly.csv'
    path antigenic_weekly, stageAs: 'antigenic_weekly.csv'
    path antigenic_audit, stageAs: 'antigenic_coverage_audit.json'
    path master_weekly, stageAs: 'master_weekly.csv'
    path results_dir, stageAs: 'results_in'
    path ml_results_dir, stageAs: 'ml_baseline_in'

    output:
    path 'workspace/results', emit: results

    script:
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results workspace/results/ml_baseline
    cp config.yaml workspace/config.yaml
    cp epi_weekly.csv workspace/data/processed/epi_weekly.csv
    cp climate_weekly.csv workspace/data/processed/climate_weekly.csv
    cp antigenic_weekly.csv workspace/data/processed/antigenic_weekly.csv
    cp antigenic_coverage_audit.json workspace/data/processed/antigenic_coverage_audit.json
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    cp -a results_in/. workspace/results/
    cp -a ml_baseline_in/. workspace/results/ml_baseline/
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/09_generate_all_plots.py
    """
}
