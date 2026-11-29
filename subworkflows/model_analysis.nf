include { FIT_MECHANISTIC_MODELS; PROFILE_AND_PLACEBO_DIAGNOSTICS; FIXED_RATE_SENSITIVITY; CLIMATE_COVARIATE_COMPARISON; M1_MULTISTART_STABILITY; MACHINE_LEARNING_BASELINE; GENERATE_FINAL_REPORT } from '../modules/artifact_analysis.nf'

workflow MODEL_ANALYSIS {
    take:
    config_yaml
    epi_weekly
    climate_weekly
    antigenic_weekly
    master_weekly
    antigenic_audit
    master_audit

    main:
    FIT_MECHANISTIC_MODELS(config_yaml, master_weekly, antigenic_audit, master_audit)
    PROFILE_AND_PLACEBO_DIAGNOSTICS(config_yaml, master_weekly, FIT_MECHANISTIC_MODELS.out.results)
    FIXED_RATE_SENSITIVITY(config_yaml, master_weekly, PROFILE_AND_PLACEBO_DIAGNOSTICS.out.results)
    CLIMATE_COVARIATE_COMPARISON(config_yaml, master_weekly, FIXED_RATE_SENSITIVITY.out.results)
    M1_MULTISTART_STABILITY(config_yaml, master_weekly, CLIMATE_COVARIATE_COMPARISON.out.results)
    MACHINE_LEARNING_BASELINE(master_weekly)
    GENERATE_FINAL_REPORT(
        config_yaml, epi_weekly, climate_weekly, antigenic_weekly, antigenic_audit, master_weekly,
        M1_MULTISTART_STABILITY.out.results, MACHINE_LEARNING_BASELINE.out.results
    )

    emit:
    fitted_results = FIT_MECHANISTIC_MODELS.out.results
    final_results = GENERATE_FINAL_REPORT.out.results
    ml_results = MACHINE_LEARNING_BASELINE.out.results
}
