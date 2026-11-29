process PREPARE_EPIDEMIOLOGY {
    tag '01 ECDC surveillance extraction'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/01_epidemiology", mode: 'copy', overwrite: true

    input:
    path config_yaml, stageAs: 'config.yaml'
    path validation_report, stageAs: 'input_validation_report.json'

    output:
    path 'workspace/data/processed/epi_weekly.csv', emit: epi
    path 'workspace/data/processed/epi_data_audit.json', emit: audit
    path 'workspace/data/raw/erviss_sentinelTestsDetectionsPositivity.csv', emit: raw_snapshot

    script:
    def projectRoot = file(params.project).toAbsolutePath().toString()
    def modeArg = params.refresh_data ? '--refresh' : (params.offline ? '--offline' : '')
    """
    set -euo pipefail
    test -s input_validation_report.json
    mkdir -p workspace/data/raw workspace/data/processed
    cp input_validation_report.json workspace/data/processed/
    cp config.yaml workspace/config.yaml
    if [ -s "${projectRoot}/data/raw/erviss_sentinelTestsDetectionsPositivity.csv" ]; then
        cp "${projectRoot}/data/raw/erviss_sentinelTestsDetectionsPositivity.csv" workspace/data/raw/
    fi
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/01_download_epi_data.py ${modeArg}
    """
}

process PREPARE_CLIMATE {
    tag '02 NASA POWER weekly climate'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/02_climate", mode: 'copy', overwrite: true

    input:
    path config_yaml, stageAs: 'config.yaml'
    path epi_weekly, stageAs: 'epi_weekly.csv'
    path validation_report, stageAs: 'input_validation_report.json'

    output:
    path 'workspace/data/processed/climate_weekly.csv', emit: climate
    path 'workspace/data/processed/climate_data_audit.json', emit: audit
    path 'workspace/data/raw/nasa_power_daily_by_city.csv', emit: raw_snapshot

    script:
    def projectRoot = file(params.project).toAbsolutePath().toString()
    def modeArg = params.refresh_data ? '--refresh' : (params.offline ? '--offline' : '')
    """
    set -euo pipefail
    test -s input_validation_report.json
    mkdir -p workspace/data/raw workspace/data/processed
    cp input_validation_report.json workspace/data/processed/
    cp config.yaml workspace/config.yaml
    cp epi_weekly.csv workspace/data/processed/epi_weekly.csv
    if [ -s "${projectRoot}/data/raw/nasa_power_daily_by_city.csv" ]; then
        cp "${projectRoot}/data/raw/nasa_power_daily_by_city.csv" workspace/data/raw/
    fi
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/02_download_climate.py ${modeArg}
    """
}

process PREPARE_SEQUENCES {
    tag '03 NCBI human H3N2 HA1 retrieval'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/03_sequences", mode: 'copy', overwrite: true

    input:
    path config_yaml, stageAs: 'config.yaml'
    path validation_report, stageAs: 'input_validation_report.json'

    output:
    path 'workspace/data/processed/h3n2_ha1_sequences.csv', emit: sequences_csv
    path 'workspace/data/processed/h3n2_ha1_sequences.fasta', emit: sequences_fasta
    path 'workspace/data/processed/sequence_retrieval_audit.json', emit: audit
    path 'workspace/data/raw/ncbi_h3n2_ha_records.gb', emit: raw_snapshot

    script:
    def projectRoot = file(params.project).toAbsolutePath().toString()
    def modeArg = params.refresh_data ? '--refresh' : (params.offline ? '--offline' : '')
    """
    set -euo pipefail
    test -s input_validation_report.json
    mkdir -p workspace/data/raw workspace/data/processed
    cp input_validation_report.json workspace/data/processed/
    cp config.yaml workspace/config.yaml
    if [ -s "${projectRoot}/data/raw/ncbi_h3n2_ha_records.gb" ]; then
        cp "${projectRoot}/data/raw/ncbi_h3n2_ha_records.gb" workspace/data/raw/
    fi
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/03_download_sequences.py ${modeArg}
    """
}

process PREPARE_ANTIGENIC_FEATURES {
    tag '04 HA1 sequence-derived features'
    container params.skip_esm ? 'h3n2-rsv-surveillance:1.0.0' : 'h3n2-rsv-surveillance-esm:1.0.0-cu126'
    containerOptions { params.skip_esm ? '' : '--runtime=nvidia --gpus all' }
    publishDir "${params.outdir}/04_antigenic", mode: 'copy', overwrite: true
    cpus 2
    memory '8 GB'
    time '24h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path epi_weekly, stageAs: 'epi_weekly.csv'
    path sequences_csv, stageAs: 'h3n2_ha1_sequences.csv'
    path reference_fasta, stageAs: 'h3_ha1_reference.fasta'
    path validation_report, stageAs: 'input_validation_report.json'

    output:
    path 'workspace/data/processed/antigenic_weekly.csv', emit: antigenic
    path 'workspace/data/processed/antigenic_coverage_audit.json', emit: audit

    script:
    def esmCommand = params.skip_esm
        ? 'python /opt/h3n2-rsv/scripts/04_build_antigenic_features.py --features-only --skip-esm'
        : 'python /opt/h3n2-rsv/scripts/04_build_antigenic_features.py --compute-esm --embeddings-only && python /opt/h3n2-rsv/scripts/04_build_antigenic_features.py --compute-esm --features-only'
    """
    set -euo pipefail
    test -s input_validation_report.json
    mkdir -p workspace/data/processed workspace/data/reference
    cp input_validation_report.json workspace/data/processed/
    cp config.yaml workspace/config.yaml
    cp epi_weekly.csv workspace/data/processed/epi_weekly.csv
    cp h3n2_ha1_sequences.csv workspace/data/processed/h3n2_ha1_sequences.csv
    cp h3_ha1_reference.fasta workspace/data/reference/h3_ha1_reference.fasta
    export H3N2_RSV_ROOT="\$PWD/workspace"
    export ESM_CACHE_DIR=/opt/esm-cache/.esm_chunks
    ${esmCommand}
    """
}

process PREPARE_MASTER_DATASET {
    tag '05 master weekly integration'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/05_master", mode: 'copy', overwrite: true

    input:
    path config_yaml, stageAs: 'config.yaml'
    path epi_weekly, stageAs: 'epi_weekly.csv'
    path climate_weekly, stageAs: 'climate_weekly.csv'
    path antigenic_weekly, stageAs: 'antigenic_weekly.csv'
    path validation_report, stageAs: 'input_validation_report.json'

    output:
    path 'workspace/data/processed/master_weekly.csv', emit: master
    path 'workspace/data/processed/master_data_audit.json', emit: audit

    script:
    """
    set -euo pipefail
    test -s input_validation_report.json
    mkdir -p workspace/data/processed
    cp input_validation_report.json workspace/data/processed/
    cp config.yaml workspace/config.yaml
    cp epi_weekly.csv workspace/data/processed/epi_weekly.csv
    cp climate_weekly.csv workspace/data/processed/climate_weekly.csv
    cp antigenic_weekly.csv workspace/data/processed/antigenic_weekly.csv
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/05_build_master.py
    """
}
