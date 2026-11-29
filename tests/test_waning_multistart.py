from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "29_m1_waning_sensitivity.py"


def _module():
    spec = importlib.util.spec_from_file_location("waning_sensitivity", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_waning_sensitivity_local_starts_are_reproducible_and_bounded():
    module = _module()
    base = {
        "beta_f0": 2.0, "beta_r0": 3.0,
        "season_f_sin": 0.2, "season_f_cos": -0.1,
        "season_r_sin": 0.3, "season_r_cos": -0.2,
        "omega_f0": 1 / 90, "omega_r0": 0.005,
        "a_f": 0.1, "a_r": -0.1,
        "q_f": 50.0, "q_r": 60.0, "k_f": 30.0, "k_r": 35.0,
        "i0_f": 0.001, "i0_r": 0.002, "r0_f": 0.3, "r0_r": 0.6,
    }
    first = module.build_start_points(base, "omega_r0", starts=3, seed=17)
    second = module.build_start_points(base, "omega_r0", starts=3, seed=17)
    assert first == second
    assert first[0] == base
    assert len(first) == 3
    for point in first:
        assert point["omega_r0"] == base["omega_r0"]
        for name in module.model.MODELS["M1_climate"]:
            if name == "omega_r0":
                continue
            lo, hi, _ = module.model.PARAMS[name]
            assert lo <= point[name] <= hi


def test_optimizer_success_at_invalid_objective_penalty_is_not_a_valid_fit():
    module = _module()
    assert module.is_valid_converged_fit({"optimizer_success": True, "loglik": -100.0})
    assert not module.is_valid_converged_fit({"optimizer_success": True, "loglik": -1e12})
    assert not module.is_valid_converged_fit({"optimizer_success": False, "loglik": -100.0})
    assert not module.is_valid_converged_fit({"optimizer_success": True, "loglik": float("nan")})
