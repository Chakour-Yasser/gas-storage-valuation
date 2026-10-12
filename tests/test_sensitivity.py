"""Tests of the sensitivity helpers."""

import numpy as np
import pytest

from src.config_loader import load_config
from src.scenario import build_scenario, simulate_paths
from src.sensitivity import apply_changes


@pytest.fixture(scope="module")
def config():
    return load_config()


def test_apply_changes_copies_and_rejects_unknown_keys(config):
    changed = apply_changes(config, [("model", "sigma_chi", 1.05)])
    assert changed["model"]["sigma_chi"] == 1.05
    assert config["model"]["sigma_chi"] == 0.70   # the original is untouched
    with pytest.raises(KeyError):
        apply_changes(config, [("model", "sigma_chii", 1.0)])


def test_common_random_numbers(config):
    """Same seed, different volatility: the factors are the same normals rescaled,
    so cases can be compared path by path."""
    base = simulate_paths(build_scenario(config), 50, 3)
    case = simulate_paths(build_scenario(apply_changes(config, [("model", "sigma_chi", 1.05),
                                                                ("model", "sigma_xi", 0.125)])), 50, 3)
    np.testing.assert_allclose(case["chi"], 1.5 * base["chi"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(case["xi"], 0.5 * base["xi"], rtol=1e-12, atol=1e-14)
