process M1_RSV_WANING_SENSITIVITY {
    tag '29 literature-informed RSV immunity-waning refits'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/extensions/waning_sensitivity", mode: 'copy', overwrite: true
    cpus 2
    memory '8 GB'
    time '72h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path master_weekly, stageAs: 'master_weekly.csv'
    path results_dir, stageAs: 'results_in'

    output:
    path 'workspace/results/tables/m1_rsv_waning_sensitivity.csv', emit: table
    path 'workspace/results/tables/m1_rsv_waning_sensitivity.json', emit: audit

    script:
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results
    cp config.yaml workspace/config.yaml
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    cp -a results_in/. workspace/results/
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/29_m1_waning_sensitivity.py --scenario ${params.waning_scenario}
    """
}

process CONDITIONAL_BAYESIAN_M1 {
    tag '30 conditional Bayesian M1 parameter diagnostic'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/extensions/bayesian_conditional", mode: 'copy', overwrite: true
    cpus 2
    memory '6 GB'
    time '12h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path master_weekly, stageAs: 'master_weekly.csv'
    path results_dir, stageAs: 'results_in'

    output:
    path 'workspace/results/bayesian_conditional', emit: results

    script:
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results
    cp config.yaml workspace/config.yaml
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    cp -a results_in/. workspace/results/
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/30_bayesian_conditional_m1.py --draws ${params.bayes_draws} --burnin ${params.bayes_burnin} --chains ${params.bayes_chains}
    """
}

process STOCHASTIC_TAU_LEAP {
    tag '31 stochastic binomial tau-leap projection'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/extensions/stochastic", mode: 'copy', overwrite: true
    cpus 2
    memory '6 GB'
    time '24h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path master_weekly, stageAs: 'master_weekly.csv'
    path results_dir, stageAs: 'results_in'

    output:
    path 'workspace/results/stochastic', emit: results

    script:
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results
    cp config.yaml workspace/config.yaml
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    cp -a results_in/. workspace/results/
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/31_stochastic_projection.py --replicates ${params.stochastic_replicates} --population ${params.population_size}
    """
}

process VACCINATION_SCENARIOS {
    tag '32 hypothetical leaky-vaccine scenarios'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/extensions/vaccination_scenarios", mode: 'copy', overwrite: true
    cpus 1
    memory '4 GB'
    time '12h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path master_weekly, stageAs: 'master_weekly.csv'
    path results_dir, stageAs: 'results_in'

    output:
    path 'workspace/results/vaccination_scenarios', emit: results

    script:
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results
    cp config.yaml workspace/config.yaml
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    cp -a results_in/. workspace/results/
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/32_vaccination_scenarios.py
    """
}

process M1_NUMERICAL_AUDIT_SUITE {
    tag 'M1 multi-algorithm optimality audit suite'
    container 'h3n2-rsv-surveillance:1.0.0'
    publishDir "${params.outdir}/extensions/m1_global_audit", mode: 'copy', overwrite: true
    cpus 2
    memory '12 GB'
    time '168h'

    input:
    path config_yaml, stageAs: 'config.yaml'
    path master_weekly, stageAs: 'master_weekly.csv'
    path results_dir, stageAs: 'results_in'

    output:
    path 'workspace/results/global_optimality', emit: results
    path 'workspace/results/logs/m1_optimality_suite/suite_manifest.json', emit: manifest

    script:
    def executeArg = params.m1_audit_plan_only ? '--plan-only' : ''
    def presetArg = params.m1_audit_preset
    """
    set -euo pipefail
    mkdir -p workspace/data/processed workspace/results/global_optimality workspace/results/logs/m1_optimality_suite
    cp config.yaml workspace/config.yaml
    cp master_weekly.csv workspace/data/processed/master_weekly.csv
    cp -a results_in/. workspace/results/
    export H3N2_RSV_ROOT="\$PWD/workspace"
    python /opt/h3n2-rsv/scripts/run_m1_optimality_suite.py ${executeArg} --global-preset ${presetArg}
    """
}
