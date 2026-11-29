nextflow.enable.dsl=2

include { DATA_PREPARATION } from './subworkflows/data_preparation.nf'
include { MODEL_ANALYSIS } from './subworkflows/model_analysis.nf'
include { MACHINE_LEARNING_BASELINE; GENERATE_FINAL_REPORT } from './modules/artifact_analysis.nf'
include { M1_RSV_WANING_SENSITIVITY; CONDITIONAL_BAYESIAN_M1; STOCHASTIC_TAU_LEAP; VACCINATION_SCENARIOS; M1_NUMERICAL_AUDIT_SUITE } from './modules/optional_extensions.nf'
include { RUN_TESTS } from './modules/run_tests.nf'
include { FIT_SMOKE } from './modules/fit_smoke.nf'

workflow {
    main:
    if (params.stage == 'tests') {
        RUN_TESTS()
    } else {
        def projectRoot = file(params.project).toAbsolutePath()
        if (!projectRoot.exists()) error "Project directory does not exist: ${projectRoot}"
        def configPath = projectRoot.resolve('config.yaml')
        def refFasta = projectRoot.resolve('data/reference/h3_ha1_reference.fasta')
        // A previous --stage data run publishes its artefacts below params.outdir.
        // A previous --stage fit run publishes the accumulated result bundle at 09_report/results.
        def workflowOut = file(params.outdir).toAbsolutePath()
        def masterPath = workflowOut.resolve('05_master/workspace/data/processed/master_weekly.csv')
        def epiPath = workflowOut.resolve('01_epidemiology/workspace/data/processed/epi_weekly.csv')
        def climatePath = workflowOut.resolve('02_climate/workspace/data/processed/climate_weekly.csv')
        def antigenicPath = workflowOut.resolve('04_antigenic/workspace/data/processed/antigenic_weekly.csv')
        def antigenicAuditPath = workflowOut.resolve('04_antigenic/workspace/data/processed/antigenic_coverage_audit.json')
        def masterAuditPath = workflowOut.resolve('05_master/workspace/data/processed/master_data_audit.json')
        def resultsPath = workflowOut.resolve('09_report/workspace/results')
        if (params.offline && params.refresh_data) error 'Choose either --offline or --refresh_data, not both.'

        if (params.stage == 'ml_baseline') {
            def mlMaster = projectRoot.resolve('data/processed/master_weekly.csv')

            if (!mlMaster.exists()) {
                error "ML baseline input is missing: ${mlMaster}"
            }

            MACHINE_LEARNING_BASELINE(Channel.value(mlMaster))

        } else if (params.stage == 'fit_smoke') {
            def smokeMaster = projectRoot.resolve('data/processed/master_weekly.csv')
            def smokeAudit = projectRoot.resolve('data/processed/antigenic_coverage_audit.json')

            [configPath, smokeMaster, smokeAudit].each { p ->
                if (!p.exists()) {
                    error "Required fit-smoke input is missing: ${p}"
                }
            }

            FIT_SMOKE(
                Channel.value(configPath),
                Channel.value(smokeMaster),
                Channel.value(smokeAudit)
            )

        } else if (params.stage in ['all', 'data']) {
            // Preview validates the workflow graph without requiring local source-data snapshots.
            // Real executions still require every input before launching data-preparation processes.
            if (!workflow.preview) {
                [configPath, refFasta].each { p ->
                    if (!p.exists()) error "Required data-preparation input is missing: ${p}"
                }
            }

            def prepared = DATA_PREPARATION(
                Channel.value(configPath), Channel.value(refFasta)
            )
            if (params.stage == 'all') {
                MODEL_ANALYSIS(
                    Channel.value(configPath), prepared.out.epi, prepared.out.climate,
                    prepared.out.antigenic, prepared.out.master,
                    prepared.out.antigenic_audit, prepared.out.master_audit
                )
            }
        } else if (params.stage == 'fit') {
            [configPath, masterPath, epiPath, climatePath, antigenicPath,
             antigenicAuditPath, masterAuditPath].each { p ->
                if (!p.exists()) error "Prepared analysis input is missing: ${p}. Run --stage data with the same --outdir first, or use --stage all."
            }
            MODEL_ANALYSIS(
                Channel.value(configPath), Channel.value(epiPath), Channel.value(climatePath),
                Channel.value(antigenicPath), Channel.value(masterPath),
                Channel.value(antigenicAuditPath), Channel.value(masterAuditPath)
            )
        } else if (params.stage == 'report') {
            def reportResultsPath = workflowOut.resolve('11_m1_stability/workspace/results')
            def mlResultsPath = workflowOut.resolve('12_ml_baseline/workspace/results/ml_baseline')

            [configPath, epiPath, climatePath, antigenicPath, antigenicAuditPath,
             masterPath, reportResultsPath, mlResultsPath].each { p ->
                if (!p.exists()) {
                    error "Required report input is missing: ${p}. Complete --stage fit with the same --outdir first."
                }
            }

            GENERATE_FINAL_REPORT(
                Channel.value(configPath),
                Channel.value(epiPath),
                Channel.value(climatePath),
                Channel.value(antigenicPath),
                Channel.value(antigenicAuditPath),
                Channel.value(masterPath),
                Channel.value(reportResultsPath),
                Channel.value(mlResultsPath)
            )
        } else if (params.stage in ['extensions', 'waning', 'bayesian', 'stochastic', 'vaccination']) {
            [configPath, masterPath, resultsPath.resolve('tables/fit_results.json'),
             resultsPath.resolve('tables/fit_run_metadata.json')].each { p ->
                if (!p.exists()) error "A completed fitted-model input is required for extensions: ${p}. Run --stage fit with the same --outdir first, or use --stage all."
            }
            def cfg = Channel.value(configPath)
            def master = Channel.value(masterPath)
            def results = Channel.value(resultsPath)
            if (params.stage == 'extensions' || params.stage == 'waning') M1_RSV_WANING_SENSITIVITY(cfg, master, results)
            if (params.stage == 'extensions' || params.stage == 'bayesian') CONDITIONAL_BAYESIAN_M1(cfg, master, results)
            if (params.stage == 'extensions' || params.stage == 'stochastic') STOCHASTIC_TAU_LEAP(cfg, master, results)
            if (params.stage == 'extensions' || params.stage == 'vaccination') VACCINATION_SCENARIOS(cfg, master, results)
        } else if (params.stage == 'm1_audit') {
            [configPath, masterPath, resultsPath.resolve('tables/fit_results.json'),
             resultsPath.resolve('tables/fit_run_metadata.json')].each { p ->
                if (!p.exists()) error "A completed M1 fit is required for the optimality audit: ${p}. Run --stage fit with the same --outdir first."
            }
            M1_NUMERICAL_AUDIT_SUITE(Channel.value(configPath), Channel.value(masterPath), Channel.value(resultsPath))
        } else {
            error "Unknown --stage ${params.stage}. Use all, data, fit, report, fit_smoke, ml_baseline, tests, extensions, waning, bayesian, stochastic, vaccination, m1_audit."
        }
    }
}
