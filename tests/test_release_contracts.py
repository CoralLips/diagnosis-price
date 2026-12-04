"""Public examples and invariances that matter when integrating a finite game."""
from pathlib import Path
import re

import numpy as np
import pytest

from diagnosis_price import Probe, binary_pair_channel, solve_matrix, solve_tree


@pytest.mark.parametrize("readme", ["README.md", "README_CN.md"])
def test_published_five_line_quick_start(readme, capsys):
    project = Path(__file__).resolve().parents[1]
    snippet = re.search(r"^\x60{3}python\n(.+?)^\x60{3}", (project/readme).read_text(encoding="utf-8"),
                        re.MULTILINE | re.DOTALL).group(1)
    assert len(snippet.splitlines()) == 5
    exec(compile(snippet, readme, "exec"), {})
    assert capsys.readouterr().out.splitlines() == ["sample_once 41.67%", "0.0192 0.1800"]


def test_worldwise_reporting_offset_leaves_the_finite_tree_policy_value_unchanged():
    table = np.array([[1.1, .07, .36], [.13, .93, .42]])
    scan = Probe(.11, [[.75, .25], [.16, .84]])
    expected = solve_tree(table, {"q":scan}, max_queries=2)
    shifted = solve_tree(table + np.array([[8.], [-3.]]), {"q":scan}, max_queries=2)
    assert np.allclose(shifted.world_regrets, expected.world_regrets, atol=1e-12, rtol=0)
    assert np.allclose(shifted.expected_queries, expected.expected_queries, atol=1e-12, rtol=0)


def test_informative_observation_has_identical_value_after_renaming_its_codes():
    table = [[1, 0, .51], [0, 1, .51]]
    likelihood = np.array([[.8, .2], [.25, .75]])
    left = solve_tree(table, {"sensor":Probe(.02, likelihood)}, max_queries=2)
    right = solve_tree(table, {"sensor":Probe(.02, likelihood[:,::-1])}, max_queries=2)
    assert np.allclose(left.world_regrets, right.world_regrets, atol=1e-12, rtol=0)
    assert np.allclose(left.terminal_probabilities, right.terminal_probabilities, atol=1e-12, rtol=0)


def test_reported_regret_reconciles_to_terminal_rewards_plus_actual_spend():
    table = np.array([[1., 0., .5], [0., .9, .5]])
    channel = binary_pair_channel("meter", [0, 1], .2, .35)
    sol = solve_tree(table, {"meter":Probe(.017, channel)}, max_queries=2)
    expected = table.max(axis=1) - np.sum(sol.terminal_probabilities*table,axis=1) + sol.expected_costs
    assert np.allclose(sol.world_regrets, expected, atol=1e-12, rtol=0)
    assert np.allclose(sol.terminal_probabilities.sum(axis=1), 1., atol=1e-12, rtol=0)


def test_dominated_extra_terminal_action_preserves_matrix_value():
    base = np.array([[.9, .1], [.05, 1.1]])
    candidate = np.column_stack([base, base[:,0]-.3])
    result = solve_matrix(candidate)
    assert result.regret == pytest.approx(solve_matrix(base).regret, abs=1e-12, rel=0)
    assert result.action_probabilities[-1] == pytest.approx(0., abs=1e-12, rel=0)
