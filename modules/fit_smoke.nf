process FIT_SMOKE {
    tag '06 numerical model smoke evaluation'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/fit_smoke", mode: 'copy', overwrite: true
    cpus 1
    memory '3 GB'
    time '1h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path master_weekly, stageAs: 'master_weekly.csv'
    path antigenic_audit, stageAs: 'antigenic_coverage_audit.json'

    output:
    path 'workspace/results/logs/quick_smoke_report.json', emit: report

    script:
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results/logs
    cp config.yaml workspace/config.yaml
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    cp antigenic_coverage_audit.json workspace/data/processed/antigenic_coverage_audit.json
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/06_fit_models.py --quick
    """
}
