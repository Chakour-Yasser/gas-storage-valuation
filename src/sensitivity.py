"""One-at-a-time sensitivity analysis of the storage value.

Every case changes a few config entries and values the storage with the
intrinsic LP, LSMC and (on a subset) rolling intrinsic.

Common random numbers: the simulation draws the same standard normals for a
given seed whatever the model parameters, so the paths of all cases are built
from the same randomness. Differences between a case and the base case are
then computed path by path (paired), which gives much tighter confidence
intervals than independent runs.
"""

import copy

import numpy as np

from src.intrinsic import schedule_discounted_cash_flows, schedule_violations, solve_intrinsic
from src.lsmc import lsmc_backward, lsmc_forward
from src.rolling_intrinsic import run_rolling_intrinsic
from src.scenario import build_scenario, simulate_paths


def apply_changes(config, changes):
    """Copy of the config with entries replaced. changes: list of (section, key, value)."""
    case_config = copy.deepcopy(config)
    for section, key, value in changes:
        if key not in case_config[section]:
            raise KeyError("Unknown config entry {}.{}".format(section, key))
        case_config[section][key] = value
    return case_config


def value_case(case_config, n_rolling_paths, n_workers):
    """Value one case. Returns per-path values (NumPy arrays) and summary numbers."""
    scenario = build_scenario(case_config)
    contract = scenario["contract"]

    intrinsic = solve_intrinsic(contract, scenario["daily_forward"], scenario["discount"])

    lsmc_cfg = case_config["lsmc"]
    regression = simulate_paths(scenario, int(lsmc_cfg["n_paths_regression"]),
                                int(lsmc_cfg["seed_regression"]))
    valuation = simulate_paths(scenario, int(case_config["valuation"]["n_paths"]),
                               int(case_config["valuation"]["seed"]))

    # Control variate: the fixed intrinsic schedule (expectation = intrinsic value).
    control = schedule_discounted_cash_flows(contract, valuation["spot"], intrinsic["net_volume"],
                                             scenario["discount"]).sum(axis=1)

    policy, _ = lsmc_backward(contract, regression["spot"], scenario["discount"], lsmc_cfg,
                              factors=regression)
    lsmc_values, lsmc_volumes, _ = lsmc_forward(contract, valuation["spot"], scenario["discount"],
                                                policy, factors=valuation)

    rolling_volumes = run_rolling_intrinsic(scenario, valuation["chi"][:n_rolling_paths],
                                            valuation["xi"][:n_rolling_paths],
                                            int(case_config["rolling_intrinsic"]["reoptimisation_interval_days"]),
                                            n_workers=n_workers)
    rolling_values = schedule_discounted_cash_flows(contract, valuation["spot"][:n_rolling_paths],
                                                    rolling_volumes, scenario["discount"]).sum(axis=1)

    max_violation = max(max(schedule_violations(contract, lsmc_volumes).values()),
                        max(schedule_violations(contract, rolling_volumes).values()))

    return {
        "intrinsic_value": intrinsic["value"],
        "control": control,
        "lsmc": lsmc_values,
        "rolling": rolling_values,
        "max_violation": max_violation,
    }
