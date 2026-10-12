"""Step 6: sensitivity analysis (one parameter at a time around the base case).

Run from the repository root:
    python -m scripts.run_step6_sensitivity

For each case: intrinsic value (exact), LSMC on all valuation paths and weekly
rolling intrinsic on the first paths. All cases share the same random numbers,
so changes vs the base case are paired, path by path, with 95% CIs.
"""

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config_loader import REPO_ROOT, load_config
from src.evaluation import (control_variate_confidence_interval, difference_confidence_interval,
                            print_table, save_table_csv)
from src.sensitivity import apply_changes, value_case

FIGURE_DIR = REPO_ROOT / "results" / "figures"
TABLE_DIR = REPO_ROOT / "results" / "tables"

BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"

# (parameter, label, changes). The base case comes first.
CASES = [
    ("base", "base case", []),
    ("sigma_chi", "0.35", [("model", "sigma_chi", 0.35)]),
    ("sigma_chi", "1.05", [("model", "sigma_chi", 1.05)]),
    ("sigma_xi", "0.125", [("model", "sigma_xi", 0.125)]),
    ("sigma_xi", "0.375", [("model", "sigma_xi", 0.375)]),
    ("kappa", "2", [("model", "kappa", 2.0)]),
    ("kappa", "8", [("model", "kappa", 8.0)]),
    ("rho", "-0.6", [("model", "rho", -0.6)]),
    ("rho", "0.3", [("model", "rho", 0.3)]),
    ("discount rate", "0%", [("contract", "discount_rate", 0.0)]),
    ("discount rate", "6%", [("contract", "discount_rate", 0.06)]),
    ("volume (rates scaled)", "x0.5", [("contract", "working_volume", 500000.0)]),
    ("volume (rates scaled)", "x2", [("contract", "working_volume", 2000000.0)]),
    ("speed (same volume)", "x0.5", [("contract", "full_injection_days", 300.0),
                                     ("contract", "full_withdrawal_days", 180.0)]),
    ("speed (same volume)", "x1.5", [("contract", "full_injection_days", 100.0),
                                     ("contract", "full_withdrawal_days", 60.0)]),
]

# Base values of each parameter, for the tornado labels.
BASE_LABELS = {
    "sigma_chi": "0.70", "sigma_xi": "0.25", "kappa": "4", "rho": "-0.2",
    "discount rate": "3%", "speed (same volume)": "x1",
}


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY)


def plot_tornado(rows, path):
    """Change in LSMC value vs base for each parameter, low and high values."""
    parameters = []
    for row in rows:
        if row["parameter"] in BASE_LABELS and row["parameter"] not in parameters:
            parameters.append(row["parameter"])

    # Sort parameters by the size of their largest effect (biggest on top).
    def largest_effect(parameter):
        size = 0.0
        for row in rows:
            if row["parameter"] == parameter:
                size = max(size, abs(row["delta_lsmc"]))
        return size

    parameters.sort(key=largest_effect, reverse=True)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    y_labels = []
    for i in range(len(parameters)):
        parameter = parameters[i]
        case_rows = []
        for row in rows:
            if row["parameter"] == parameter:
                case_rows.append(row)
        # Effects whose CIs all contain 0 get one note instead of overlapping labels.
        not_significant = True
        for row in case_rows:
            if row["delta_low"] > 0.0 or row["delta_high"] < 0.0:
                not_significant = False
        if not_significant:
            values = []
            for row in case_rows:
                values.append(row["case"])
            ax.plot([0.0], [i], marker="|", markersize=14, color=INK)
            ax.text(0.15, i, "no significant effect ({})".format(" and ".join(values)),
                    va="center", ha="left", fontsize=9, color=INK_SECONDARY)
            y_labels.append("{} (base {})".format(parameter, BASE_LABELS[parameter]))
            continue
        for row in case_rows:
            delta = row["delta_lsmc"] / 1e6
            colour = BLUE if delta >= 0 else ORANGE
            ax.barh(i, delta, height=0.6, color=colour)
            ax.errorbar([delta], [i], xerr=[[delta - row["delta_low"] / 1e6],
                                            [row["delta_high"] / 1e6 - delta]],
                        fmt="none", color=INK, capsize=3, linewidth=1.0)
            ha = "left" if delta >= 0 else "right"
            offset = 0.08 if delta >= 0 else -0.08
            ax.text(delta + offset, i, row["case"], va="center", ha=ha, fontsize=9, color=INK)
        y_labels.append("{} (base {})".format(parameter, BASE_LABELS[parameter]))
    ax.axvline(0.0, color=INK_SECONDARY, linewidth=1.0)
    ax.set_yticks(np.arange(len(parameters)))
    ax.set_yticklabels(y_labels)
    ax.invert_yaxis()
    x_max = 0.0
    for row in rows:
        if row["parameter"] in BASE_LABELS:
            x_max = max(x_max, abs(row["delta_low"]) / 1e6, abs(row["delta_high"]) / 1e6)
    ax.set_xlim(-x_max - 0.6, x_max + 0.6)
    ax.set_xlabel("Change in LSMC storage value vs base (million EUR), 95% CI")
    ax.set_title("Sensitivity of the storage value (base 9.99M EUR)", color=INK, loc="left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_decomposition(rows, path):
    """Intrinsic and extrinsic value for each case (stacked bars)."""
    labels = []
    intrinsic = []
    extrinsic = []
    for row in rows:
        if row["parameter"] == "base":
            labels.append("base case")
        else:
            labels.append("{} = {}".format(row["parameter"], row["case"]))
        intrinsic.append(row["intrinsic"] / 1e6)
        extrinsic.append(row["extrinsic"] / 1e6)
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(y, intrinsic, height=0.65, color=BLUE, label="Intrinsic")
    ax.barh(y, extrinsic, left=intrinsic, height=0.65, color=ORANGE, label="Extrinsic (LSMC - intrinsic)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Value (million EUR)")
    ax.set_title("Intrinsic and extrinsic value by case", color=INK, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    config = load_config()
    level = float(config["simulation"]["confidence_level"])
    n_rolling = int(config["sensitivity"]["n_paths_rolling"])
    n_workers = int(config["rolling_intrinsic"]["n_workers"])

    results = []
    start = time.perf_counter()
    for parameter, case, changes in CASES:
        case_start = time.perf_counter()
        result = value_case(apply_changes(config, changes), n_rolling, n_workers)
        results.append(result)
        print("  {:24s} {:8s} done in {:.0f} s".format(parameter, case, time.perf_counter() - case_start),
              flush=True)
    print("Total time: {:.1f} min".format((time.perf_counter() - start) / 60.0))
    print()

    base = results[0]
    rows = []
    for i in range(len(CASES)):
        parameter, case, changes = CASES[i]
        r = results[i]
        ci_lsmc = control_variate_confidence_interval(r["lsmc"], r["control"], r["intrinsic_value"], level)
        ci_rolling = control_variate_confidence_interval(r["rolling"], r["control"][:n_rolling],
                                                         r["intrinsic_value"], level)
        lsmc_minus_rolling = difference_confidence_interval(r["lsmc"][:n_rolling], r["rolling"], level)
        # Change vs base, path by path. The difference of the two control variates
        # has a known mean (difference of intrinsic values), which tightens the CI.
        if i == 0:
            delta = {"mean": 0.0, "low": 0.0, "high": 0.0}   # base vs itself
        else:
            delta = control_variate_confidence_interval(
                r["lsmc"] - base["lsmc"], r["control"] - base["control"],
                r["intrinsic_value"] - base["intrinsic_value"], level)
        rows.append({
            "parameter": parameter,
            "case": case,
            "intrinsic": r["intrinsic_value"],
            "lsmc": ci_lsmc["mean"],
            "lsmc_low": ci_lsmc["low"],
            "lsmc_high": ci_lsmc["high"],
            "extrinsic": ci_lsmc["mean"] - r["intrinsic_value"],
            "extrinsic_pct": 100.0 * (ci_lsmc["mean"] - r["intrinsic_value"]) / r["intrinsic_value"],
            "delta_lsmc": delta["mean"],
            "delta_low": delta["low"],
            "delta_high": delta["high"],
            "rolling": ci_rolling["mean"],
            "rolling_low": ci_rolling["low"],
            "rolling_high": ci_rolling["high"],
            "lsmc_minus_rolling": lsmc_minus_rolling["mean"],
            "lmr_low": lsmc_minus_rolling["low"],
            "lmr_high": lsmc_minus_rolling["high"],
            "max_violation": r["max_violation"],
        })

    print("=== Values by case (EUR, 95% CI; rolling intrinsic on the first {} paths) ===".format(n_rolling))
    print_table(rows, ["parameter", "case", "intrinsic", "lsmc", "lsmc_low", "lsmc_high", "extrinsic_pct"])
    print()
    print("=== Change in LSMC value vs base (paired, common random numbers) ===")
    print_table(rows, ["parameter", "case", "delta_lsmc", "delta_low", "delta_high"])
    print()
    print("=== Rolling intrinsic and its gap to LSMC (paired, first {} paths) ===".format(n_rolling))
    print_table(rows, ["parameter", "case", "rolling", "rolling_low", "rolling_high",
                       "lsmc_minus_rolling", "lmr_low", "lmr_high", "max_violation"])
    print()

    # Exact scaling check: with rates proportional to the volume, every method
    # is linear in the volume, so the value must scale exactly (same paths).
    print("=== Volume scaling check (should be exact) ===")
    for i in range(len(CASES)):
        if CASES[i][0] == "volume (rates scaled)":
            factor = float(CASES[i][2][0][2]) / float(config["contract"]["working_volume"])
            ratio_lsmc = results[i]["lsmc"].mean() / base["lsmc"].mean()
            ratio_intrinsic = results[i]["intrinsic_value"] / base["intrinsic_value"]
            print("  volume x{:g}: LSMC ratio {:.6f}, intrinsic ratio {:.6f}".format(
                factor, ratio_lsmc, ratio_intrinsic))
    print()

    columns = ["parameter", "case", "intrinsic", "lsmc", "lsmc_low", "lsmc_high", "extrinsic",
               "extrinsic_pct", "delta_lsmc", "delta_low", "delta_high", "rolling", "rolling_low",
               "rolling_high", "lsmc_minus_rolling", "lmr_low", "lmr_high", "max_violation"]
    save_table_csv(rows, columns, TABLE_DIR / "step6_sensitivity.csv")
    plot_tornado(rows, FIGURE_DIR / "step6_tornado.png")
    plot_decomposition(rows, FIGURE_DIR / "step6_decomposition.png")
    print("Figures saved to results/figures")
    print("Tables saved to results/tables")


if __name__ == "__main__":
    main()
