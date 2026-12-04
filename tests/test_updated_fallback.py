from pathlib import Path
import runpy

import numpy as np
import pytest


@pytest.fixture(scope="module")
def example():
    script = Path(__file__).resolve().parents[1] / "examples" / "updated_fallback.py"
    return runpy.run_path(str(script))["compare_shortlists"]()


def test_old_and_updated_lists_have_identical_price_and_reads(example):
    # Agreements that name the true bin occur with probability .7**2. When
    # readings disagree, the updated list contains truth with mass 2*.7*.3.
    np.testing.assert_allclose(example["evidence_updated_list_net_by_world"],
                               np.repeat(.7**2+.8*2*.7*.3-.06, 4), rtol=0, atol=1e-12)
    # P(disagreement|world) = 1 - (.7**2+3*.1**2) = .48.
    np.testing.assert_allclose(example["fixed_initial_list_net_by_world"],
                               [.814,.814,.430,.430], rtol=0, atol=1e-12)


def test_explicit_oracle_and_joint_world_tree_verify_worst_regret(example):
    assert example["closed_form_route"] == "needs_calibration"
    assert abs(example["best_forced_two_with_updated_list_regret"] - .234) < 1e-12
    assert abs(example["optimal_with_stopping_regret"] - .234) < 1e-12
    assert example["best_forced_two_without_updated_list_regret"] > .234
    np.testing.assert_allclose(example["optimal_expected_reads_by_world"], 2, rtol=0, atol=1e-12)


def test_same_conflict_action_refers_to_the_observed_pair(example):
    # The action "updated list" actually means A/C on one branch and C/D on another.
    assert abs(example["updated_list_probability_after_A_C"] - 1.) < 1e-12
    assert abs(example["updated_list_probability_after_C_D"] - 1.) < 1e-12
