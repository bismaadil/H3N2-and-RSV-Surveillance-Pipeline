process VALIDATE_SOURCE_INPUTS {
    tag '00 validate configuration, reference and available source snapshots'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/00_input_validation", mode: 'copy', overwrite: true

    input:
    path config_yaml, stageAs: 'config.yaml'
    path reference_fasta, stageAs: 'h3_ha1_reference.fasta'

    output:
    path 'workspace/data/processed/input_validation_report.json', emit: report

    script:
    def projectRoot = file(params.project).toAbsolutePath().toString()
    def offlineArg = params.offline ? '--offline' : ''

    """
    set -euo pipefail
    mkdir -p workspace/data/raw workspace/data/reference workspace/data/processed

    cp config.yaml workspace/config.yaml
    cp h3_ha1_reference.fasta workspace/data/reference/h3_ha1_reference.fasta

    if [ -s "${projectRoot}/data/raw/erviss_sentinelTestsDetectionsPositivity.csv" ]; then
        cp "${projectRoot}/data/raw/erviss_sentinelTestsDetectionsPositivity.csv" workspace/data/raw/
    fi

    if [ -s "${projectRoot}/data/raw/nasa_power_daily_by_city.csv" ]; then
        cp "${projectRoot}/data/raw/nasa_power_daily_by_city.csv" workspace/data/raw/
    fi

    if [ -s "${projectRoot}/data/raw/ncbi_h3n2_ha_records.gb" ]; then
        cp "${projectRoot}/data/raw/ncbi_h3n2_ha_records.gb" workspace/data/raw/
    fi

    export H3N2_RSV_ROOT="\$PWD/workspace"

    python /opt/h3n2-rsv/scripts/00_validate_inputs.py \
        --output workspace/data/processed/input_validation_report.json \
        ${offlineArg}
    """
}
