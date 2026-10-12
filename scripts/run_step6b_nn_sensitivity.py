"""Step 6b: neural network policy on the extreme short-term volatility cases.

Run from the repository root (about 80 minutes):
    python -m scripts.run_step6b_nn_sensitivity

For sigma_chi = 0.35 and 1.05 the network is retrained from scratch with the
same settings as Step 5, then compared with LSMC on the same valuation paths.
The question: is the gap between the network and LSMC stable across volatility?
"""

import numpy as np

from src.config_loader import REPO_ROOT, load_config
from src.evaluation import (control_variate_confidence_interval, difference_confidence_interval,
                            print_table, ratio_confidence_interval, save_table_csv)
from src.intrinsic import schedule_discounted_cash_flows, schedule_violations, solve_intrinsic
from src.lsmc import lsmc_backward, lsmc_forward
from src.nn_policy import evaluate_policy, train_policy
from src.scenario import build_scenario, simulate_paths
from src.sensitivity import apply_changes

TABLE_DIR = REPO_ROOT / "results" / "tables"

CASES = [
    ("sigma_chi = 0.35", [("model", "sigma_chi", 0.35)]),
    ("sigma_chi = 1.05", [("model", "sigma_chi", 1.05)]),
]


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config()
    level = float(config["simulation"]["confidence_level"])

    rows = []
    for name, changes in CASES:
        case_config = apply_changes(config, changes)
        scenario = build_scenario(case_config)
        contract = scenario["contract"]

        intrinsic = solve_intrinsic(contract, scenario["daily_forward"], scenario["discount"])
        valuation = simulate_paths(scenario, int(case_config["valuation"]["n_paths"]),
                                   int(case_config["valuation"]["seed"]))
        control = schedule_discounted_cash_flows(contract, valuation["spot"], intrinsic["net_volume"],
                                                 scenario["discount"]).sum(axis=1)

        lsmc_cfg = case_config["lsmc"]
        regression = simulate_paths(scenario, int(lsmc_cfg["n_paths_regression"]),
                                    int(lsmc_cfg["seed_regression"]))
        policy, _ = lsmc_backward(contract, regression["spot"], scenario["discount"], lsmc_cfg,
                                  factors=regression)
        lsmc_values, _, _ = lsmc_forward(contract, valuation["spot"], scenario["discount"], policy,
                                         factors=valuation)

        nn_cfg = case_config["nn_policy"]
        validation = simulate_paths(scenario, int(nn_cfg["n_paths_validation"]),
                                    int(nn_cfg["seed_validation"]))
        print("=== {}: training the network ===".format(name), flush=True)
        network, history = train_policy(scenario, nn_cfg, validation, verbose=False)
        nn_values, nn_volumes = evaluate_policy(network, scenario, valuation)

        ci_lsmc = control_variate_confidence_interval(lsmc_values, control, intrinsic["value"], level)
        ci_nn = control_variate_confidence_interval(nn_values, control, intrinsic["value"], level)
        gap = difference_confidence_interval(nn_values, lsmc_values, level)
        captured = ratio_confidence_interval(nn_values - control, lsmc_values - control, level)
        best = max(history, key=lambda row: row["validation_value"])
        rows.append({
            "case": name,
            "intrinsic": intrinsic["value"],
            "lsmc": ci_lsmc["mean"],
            "nn": ci_nn["mean"],
            "nn_low": ci_nn["low"],
            "nn_high": ci_nn["high"],
            "nn_minus_lsmc": gap["mean"],
            "gap_low": gap["low"],
            "gap_high": gap["high"],
            "extrinsic_share": captured["ratio"],
            "best_iteration": best["iteration"],
            "max_violation": max(schedule_violations(contract, nn_volumes).values()),
        })
        print_table(rows[-1:], ["case", "lsmc", "nn", "nn_minus_lsmc", "gap_low", "gap_high",
                                "extrinsic_share", "best_iteration"])
        print(flush=True)

    columns = ["case", "intrinsic", "lsmc", "nn", "nn_low", "nn_high", "nn_minus_lsmc", "gap_low",
               "gap_high", "extrinsic_share", "best_iteration", "max_violation"]
    print("=== Neural network vs LSMC across short-term volatility ===")
    print_table(rows, columns)
    save_table_csv(rows, columns, TABLE_DIR / "step6b_nn_sensitivity.csv")
    print("Tables saved to results/tables")


if __name__ == "__main__":
    main()
