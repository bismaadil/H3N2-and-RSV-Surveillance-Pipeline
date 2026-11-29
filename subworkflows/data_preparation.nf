include { VALIDATE_SOURCE_INPUTS } from '../modules/validate_inputs.nf'
include { PREPARE_EPIDEMIOLOGY; PREPARE_CLIMATE; PREPARE_SEQUENCES; PREPARE_ANTIGENIC_FEATURES; PREPARE_MASTER_DATASET } from '../modules/artifact_data.nf'

workflow DATA_PREPARATION {
    take:
    config_yaml
    reference_fasta

    main:
    VALIDATE_SOURCE_INPUTS(config_yaml, reference_fasta)

    PREPARE_EPIDEMIOLOGY(
        config_yaml,
        VALIDATE_SOURCE_INPUTS.out.report
    )

    PREPARE_CLIMATE(
        config_yaml,
        PREPARE_EPIDEMIOLOGY.out.epi,
        VALIDATE_SOURCE_INPUTS.out.report
    )

    PREPARE_SEQUENCES(
        config_yaml,
        VALIDATE_SOURCE_INPUTS.out.report
    )

    PREPARE_ANTIGENIC_FEATURES(
        config_yaml,
        PREPARE_EPIDEMIOLOGY.out.epi,
        PREPARE_SEQUENCES.out.sequences_csv,
        reference_fasta,
        VALIDATE_SOURCE_INPUTS.out.report
    )

    PREPARE_MASTER_DATASET(
        config_yaml,
        PREPARE_EPIDEMIOLOGY.out.epi,
        PREPARE_CLIMATE.out.climate,
        PREPARE_ANTIGENIC_FEATURES.out.antigenic,
        VALIDATE_SOURCE_INPUTS.out.report
    )

    emit:
    epi = PREPARE_EPIDEMIOLOGY.out.epi
    climate = PREPARE_CLIMATE.out.climate
    sequences = PREPARE_SEQUENCES.out.sequences_csv
    antigenic = PREPARE_ANTIGENIC_FEATURES.out.antigenic
    antigenic_audit = PREPARE_ANTIGENIC_FEATURES.out.audit
    master = PREPARE_MASTER_DATASET.out.master
    master_audit = PREPARE_MASTER_DATASET.out.audit
    input_validation = VALIDATE_SOURCE_INPUTS.out.report
}
