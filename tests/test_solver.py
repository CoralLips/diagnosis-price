"""Independent finite examples for the matrix and sequence-form APIs."""
from itertools import product

import numpy as np
import pytest

from diagnosis_price.solver import (Probe, binary_channel_from_correlations, binary_pair_channel,
                                    joint_channel, solve_matrix, solve_tree)


def close(actual, expected):
    difference = np.abs(np.asarray(actual) - np.asarray(expected))
    assert np.max(difference) < 1e-12


def four_worlds(a=.4, reverse=.24, eta=.06):
    labels = np.array([0, 0, 1, 1])
    utilities = [[eta, (1 - 2*label)*severity, -(1 - 2*label)*severity]
                 for label, severity in zip(labels, (a, -reverse, a, -reverse))]
    return utilities, labels


def independent_read(labels, error):
    return np.array([[1 - error, error] if label == 0 else [error, 1 - error]
                     for label in labels])


def test_m1_indistinguishable_worlds_have_positive_regret():
    utilities = [[3, 0], [0, 2]]
    result = solve_matrix(utilities)
    close(result.regret, 6 / 5)
    close(result.action_probabilities, [3/5, 2/5])
    close(result.least_favorable_prior, [2/5, 3/5])
    close(result.world_regrets, [6/5, 6/5])


def test_m1_any_amount_of_irrelevant_side_information_is_free_but_useless():
    flat = solve_matrix([[3, 0], [0, 2]])
    tree = solve_tree([[3, 0], [0, 2]], {"noise": Probe(0, [[.4, .6], [.4, .6]])},
                      max_queries=4)
    close(tree.regret, flat.regret)
    close(tree.terminal_probabilities, [flat.action_probabilities] * 2)


def test_m1_one_disjoint_optimum_can_have_zero_regret_with_perfect_observation():
    tree = solve_tree([[7, -3, 2], [6, 4, 10]], {"truth": Probe(0, np.eye(2))}, max_queries=1)
    close(tree.regret, 0.)
    close(tree.terminal_probabilities, [[1., 0., 0.], [0., 0., 1.]])
    close(sum(tree.least_favorable_prior), 1.)


def test_m1_free_fiber_read_equals_max_of_fiber_values():
    utility = [[3, 0, -7], [0, 2, -8], [0, 1, 15]]
    fiber = [[1, 0], [1, 0], [0, 1]]
    out = solve_tree(utility, {"fiber": Probe(0., fiber)}, max_queries=1)
    close(out.regret, max(solve_matrix(utility[:2]).regret, solve_matrix(utility[2:]).regret))


def test_m2_optional_purchase_beats_forced_purchase():
    utility, labels = four_worlds(a=.4, reverse=.2, eta=0.)
    read = {"probe": Probe(.2, independent_read(labels, .1))}
    no = solve_matrix(utility)
    forced = solve_tree(utility, read, min_queries=1, max_queries=1)
    optional = solve_tree(utility, read, max_queries=1)
    close(no.regret, .4)
    close(forced.regret, 7/15)
    close(optional.regret, .35)
    close(optional.policy[()].queries["probe"], 5/12)
    close(optional.expected_costs, .2 * optional.expected_queries)


def test_m2_free_context_before_purchase_is_an_available_different_policy():
    utility = np.eye(2)
    free = Probe(0., lambda h: [[.5, 0, .5], [0, .5, .5]] if not h else None)
    paid = Probe(.3, lambda h: np.eye(2) if not h or h == (("free", 2),) else None)
    late = solve_tree(utility, {"free": free, "paid": paid}, max_queries=1)
    early = solve_tree(utility, {"free": free, "paid": paid}, max_queries=2)
    close(late.regret, .25)
    close(early.regret, .15)
    close(early.expected_queries, [1.5, 1.5])


def test_matrix_oracle_is_not_computed_across_worlds():
    result = solve_matrix([[100, 102], [-1, 0]], oracle=[103, 4])
    close(result.regret, 4)
    close(result.world_regrets, [1, 4])


def test_sequence_form_agrees_with_enumeration_of_all_pure_one_read_plans():
    utility = np.array([[2., -3., 1.], [4., 7., -2.], [1., 1.5, 6.]])
    channels = {"s": Probe(.13, [[.9, .1], [.25, .75], [.7, .3]]),
                "t": Probe(.08, [[.3, .2, .5], [.7, 0, .3], [.1, .1, .8]])}
    columns = [*utility.T]
    for probe in channels.values():
        kernel = np.asarray(probe.channel)
        for mapping in product(range(utility.shape[1]), repeat=kernel.shape[1]):
            columns.append(np.sum(kernel * utility[:, mapping], axis=1) - probe.cost)
    explicit = solve_matrix(np.array(columns).T, oracle=utility.max(axis=1))
    tree = solve_tree(utility, channels, max_queries=1)
    close(explicit.regret, tree.regret)
    close(tree.terminal_probabilities.sum(axis=1), np.ones(len(utility)))
    close(tree.expected_costs + utility.max(axis=1) - (tree.terminal_probabilities*utility).sum(axis=1),
          tree.world_regrets)
    for decision in tree.policy.values():
        close(decision.actions.sum() + sum(decision.queries.values()), 1.)


def test_history_specific_fallback_uses_public_history():
    table = [[0., 0.], [0., 0.]]
    def after(history):
        if not history:
            return table
        return [[1., 0.], [0., 1.]]
    out = solve_tree(table, {"demonstration": Probe(.16, np.eye(2))}, max_queries=1,
                     oracle=[1., 1.], leaf_utilities=after)
    close(out.regret, .16)
    close(out.world_regrets, [.16, .16])


def test_correlated_different_probes_can_have_a_silent_first_reply():
    # Neither read alone identifies the world. Only their parity does.
    def second(history):
        if not history or history[0][0] != "first" or len(history) != 1:
            return None
        bit = history[0][1]
        return np.eye(2) if bit == 0 else np.eye(2)[:, ::-1]
    probes = {"first": Probe(.07, lambda h: [[.5,.5]]*2 if not h else None),
              "second": Probe(.08, second)}
    close(solve_tree(np.eye(2), probes, max_queries=1).regret, .5)
    out = solve_tree(np.eye(2), probes, max_queries=2)
    close(out.regret, .15)
    close(out.expected_queries, [2,2])


@pytest.mark.parametrize("k", [.021, .03, .045, .1, .17])
def test_m3_all_meaningful_middle_prices_stop_with_one_read(k):
    utility, labels = four_worlds()
    read = {"q": Probe(k, independent_read(labels, .2))}
    out = solve_tree(utility, read, max_queries=4)
    p = (1-.8)/(.6*.8)
    close(out.regret, .24 + p*(.06+k))
    close(out.policy[()].queries["q"], p)
    close(out.expected_queries, np.repeat(p, 4))


@pytest.mark.parametrize("rho", [-.25, 0., .2, .5, .8, 1.])
@pytest.mark.parametrize("k", [0.003, 0.01, 0.0192, 0.025, 0.18, 0.195])
def test_m3_m4_exact_two_read_regret_against_closed_forms(rho, k):
    utility, labels = four_worlds()
    channel = binary_pair_channel("q", labels, error_rate=.2, rho=rho)
    closed_k_low = .06 * (1 - .6**2) * (1-rho)/2
    p = 5/12
    one = .24 + p * (.06 + k)
    two = one - p * (closed_k_low - k)
    outcome = solve_tree(utility, {"q": Probe(k, channel)}, max_queries=2)
    close(outcome.regret, min(.34, one, two))


def latent_three_read_law(labels, low, high, high_weight):
    tensor = np.empty((len(labels), 2, 2, 2))
    for i, label in enumerate(labels):
        for bits in product((0,1), repeat=3):
            errs = sum(b != label for b in bits)
            tensor[(i, *bits)] = sum(w * rate**errs * (1-rate)**(3-errs) for w, rate in
                                      [(1-high_weight, low), (high_weight, high)])
    return tensor


def test_m4_all_pairs_identical_but_third_read_has_different_value():
    utility, labels = four_worlds()
    law_a = latent_three_read_law(labels, 0., .6, 1/3)
    law_b = latent_three_read_law(labels, .1, 1., 1/9)
    for axis in range(1,4):
        pair = law_a.sum(axis=axis)
        close(pair, law_b.sum(axis=axis))
        close(pair[0], [[.72, .08], [.08, .12]])
    def optimum(law, budget):
        return solve_tree(utility, {"q": Probe(.01, joint_channel("q", law))}, max_queries=budget)
    two_a, two_b = optimum(law_a, 2), optimum(law_b, 2)
    three_a, three_b = optimum(law_a, 3), optimum(law_b, 3)
    close(two_a.regret, two_b.regret)
    close(three_a.regret, two_a.regret)
    close(three_b.regret, 0.268021978021978)
    assert two_b.regret - three_b.regret > .001


def test_joint_law_with_zero_support_world_history_does_not_create_information():
    law = np.zeros((2,2,2))
    law[0,0,0], law[1,1,1] = 1., 1.
    kernel = joint_channel("check", law)
    close(kernel(()), np.eye(2))
    close(kernel((("check", 0),))[0], [1., 0.])
    assert kernel((("check", 0), ("check", 0))) is None
    obtained = solve_tree(np.eye(2), {"check": Probe(.007, kernel)}, max_queries=4)
    close(obtained.regret, .007)


def test_custom_error_rates_and_correlation_matrix_match_conditional_second_read():
    rates = [.2, .45]
    corr = .3
    both = .2*.45 + corr*np.sqrt(.2*.8*.45*.55)
    kernel = binary_channel_from_correlations("q", [0,1], rates, [[1,corr],[corr,1]])
    close(kernel(()), [[.8,.2],[.2,.8]])
    close(kernel((("q",1),))[0,1], both/.2)
    close(kernel((("q",0),))[0,1], (.45-both)/.8)


def test_three_read_correlations_require_joint_law_and_match_it():
    law = latent_three_read_law([0], .1, 1, 1/9)[0]
    corr = np.full((3,3), .5)
    np.fill_diagonal(corr, 1)
    with pytest.raises(ValueError, match="pairwise correlations"):
        binary_channel_from_correlations("q", [0,1], [.2]*3, corr)
    verified = binary_channel_from_correlations("q", [0,1], [.2]*3, corr, joint_error_law=law)
    explicit = joint_channel("q", [law, np.flip(law)])
    for length in range(3):
        for observed in product([0,1], repeat=length):
            history = tuple(("q", i) for i in observed)
            close(verified(history), explicit(history))
    with pytest.raises(ValueError, match="disagrees"):
        binary_channel_from_correlations("q", [0,1], [.2]*3, np.eye(3), joint_error_law=law)


@pytest.mark.parametrize("matrix", [[[1,0],[1,1]], [[0,0],[0,0]], [[1,0]], [[1,2],[2,1]]])
def test_invalid_correlation_matrix(matrix):
    with pytest.raises(ValueError, match="correlation_matrix"):
        binary_channel_from_correlations("q", [0,1], [.2,.2], matrix)


@pytest.mark.parametrize("bad", [[], [1,2], np.empty((2,0)), [[1],[np.nan]], [[1+2j]]])
def test_ill_formed_utility_matrix(bad):
    with pytest.raises(ValueError):
        solve_matrix(bad)


@pytest.mark.parametrize("bad", [-1, .5, True, None])
def test_bad_budget(bad):
    with pytest.raises(ValueError):
        solve_tree(np.eye(2), {}, max_queries=bad)


@pytest.mark.parametrize("bad", [[[.5,.7],[.2,.8]], [[1,-.1],[.5,.5]],
                                  [[.5,.5]], [1.,0.], [[1,np.inf],[0,1]]])
def test_bad_response_law(bad):
    with pytest.raises(ValueError):
        solve_tree(np.eye(2), {"q":Probe(.1, bad)}, max_queries=2)


@pytest.mark.parametrize("e,rho", [(.1, -.9), (0., .5), (1., .7), (.2, 1.1),
                                   (np.nan, 0), (.2, -2.), (.5, np.inf)])
def test_infeasible_joint_errors(e,rho):
    with pytest.raises(ValueError):
        binary_pair_channel("q", [0,1], e, rho)


@pytest.mark.parametrize("bad", [None, [1], [1,0], [1,np.nan]])
def test_bad_reference_for_history_dependent_payoffs(bad):
    with pytest.raises(ValueError):
        solve_tree(np.eye(2), {}, max_queries=0, oracle=bad, leaf_utilities=lambda h: np.eye(2))


def test_mandatory_read_when_channels_are_exhausted():
    with pytest.raises(ValueError, match="feasible"):
        solve_tree(np.eye(2), {"q":Probe(.1, joint_channel("q", np.eye(2)))},
                   min_queries=2, max_queries=2)


def test_negative_price_rejected():
    with pytest.raises(ValueError, match="cost"):
        solve_tree(np.eye(2), {"q":Probe(-.01, np.eye(2))}, max_queries=1)


def test_no_probe_matches_matrix():
    matrix = [[.03, .95], [.8, 0]]
    flat = solve_matrix(matrix)
    tree = solve_tree(matrix, {}, max_queries=0)
    close(tree.regret, flat.regret)
    close(tree.policy[()].actions, flat.action_probabilities)
    close(tree.expected_queries, [0., 0.])


@pytest.mark.parametrize("unit", [1e-12, 1e-9, 1e8, 1e18])
def test_changing_the_utility_unit_preserves_both_optimal_policies(unit):
    utilities = np.eye(2)*unit
    matrix = solve_matrix(utilities)
    close(matrix.action_probabilities, [.5, .5])
    close(matrix.regret/unit, .5)
    probe = Probe(.1*unit, np.eye(2))
    tree = solve_tree(utilities, {"read": probe}, max_queries=1)
    close(tree.expected_queries, [1., 1.])
    close(tree.regret/unit, .1)
