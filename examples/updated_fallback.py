"""Controlled four-bin example: price an evidence-updated shortlist.

Run after installation: python examples/updated_fallback.py
One item is in bin A, B, C, or D. Each scan reports the true bin with
probability .70 and each other bin with .10, independently given the item.
Dispatching to the true bin earns 1. Sending a two-bin shortlist earns .80
if it contains the item and 0 otherwise. A scan costs .03 in the same unit.
The old shortlist is always A/B. The updated shortlist can name the two
distinct bins the scanner actually reported. These are stipulated returns.
"""
import json
import numpy as np

from diagnosis_price import Probe, recommend_diagnosis, solve_tree


def compare_shortlists():
    price, list_credit = .03, .80
    table = np.zeros((4, 6))
    table[:, :4] = np.eye(4)                 # Direct dispatch to A, B, C or D.
    table[:2, 4] = list_credit               # Fixed list A/B; action 5 is unavailable initially.
    kernel = np.full((4, 4), .10)
    np.fill_diagonal(kernel, .70)
    probes = {"scan": Probe(price, kernel)}
    oracle = np.ones(4)                      # Informed dispatch earns 1 in each world.

    def with_updated_list(history):
        leaf = table.copy()
        bins = {observation for _, observation in history}
        if len(history) == 2 and len(bins) == 2:
            leaf[list(bins), 5] = list_credit
        return leaf

    # First compare two published rules holding the number of scans fixed.
    # The policy is measurable in the readings; the hidden bin is used to score it.
    old_net, updated_net = np.full(4, -2*price), np.full(4, -2*price)
    for first in range(4):
        for second in range(4):
            prob = kernel[:, first] * kernel[:, second]
            old_action = first if first == second else 4
            new_action = first if first == second else 5
            old_net += prob * table[:, old_action]
            leaf = with_updated_list((("scan", first), ("scan", second)))
            updated_net += prob * leaf[:, new_action]

    # The theorem prices fixed fallback utility in a *binary* game. Route this
    # multi-bin, evidence-dependent decision to the calibrated finite tree.
    advice = recommend_diagnosis(cost=price, model_applies=False)
    if advice.regime != "needs_calibration":
        raise RuntimeError("A closed-form quote was issued outside its model")
    old_game = solve_tree(table, probes, min_queries=2, max_queries=2)
    forced = solve_tree(table, probes, min_queries=2, max_queries=2,
                        leaf_utilities=with_updated_list, oracle=oracle)
    optional = solve_tree(table, probes, max_queries=2,
                          leaf_utilities=with_updated_list, oracle=oracle)
    return {"world_order":list("ABCD"), "price":price, "readings_per_fixed_rule":2,
            "closed_form_route":advice.regime,
            "fixed_initial_list_net_by_world":old_net.tolist(),
            "evidence_updated_list_net_by_world":updated_net.tolist(),
            "best_forced_two_without_updated_list_regret":old_game.regret,
            "best_forced_two_with_updated_list_regret":forced.regret,
            "optimal_with_stopping_regret":optional.regret,
            "optimal_expected_reads_by_world":optional.expected_queries.tolist(),
            "updated_list_probability_after_A_C":optional.policy[(("scan", 0), ("scan", 2))].actions[5],
            "updated_list_probability_after_C_D":optional.policy[(("scan", 2), ("scan", 3))].actions[5]}


if __name__ == "__main__":
    print(json.dumps(compare_shortlists(), indent=2))
