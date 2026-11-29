process RUN_TESTS {
    tag 'Python unit and contract tests'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/tests", mode: 'copy', overwrite: true

    output:
    path 'pytest_report.txt', emit: report

    script:
    """
    set -euo pipefail
    TASK_DIR=\$PWD
    cd /opt/h3n2-rsv
    python -m pytest -q | tee "\$TASK_DIR/pytest_report.txt"
    """
}
