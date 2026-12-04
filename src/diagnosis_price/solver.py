"""Finite minimax regret for a single decision maker facing a fixed unknown world.

Utility rows are worlds, columns are terminal actions, and higher is better.
The reference action knows the world and pays its terminal cost, included in
the input utility table. It pays no probe costs. LPs solve the specified finite
game up to floating-point accuracy. The size of a full tree grows with depth.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


History = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Probe:
    """A price and a world × observation likelihood, conditional on history.

    A fixed array implies a fresh conditionally independent response on each
    use. A callback gets the entire ordered history. Return None at a history
    to disable this probe, or use joint_channel for correlated repeat readings.
    """

    cost: float
    channel: object


@dataclass(frozen=True)
class MatrixResult:
    regret: float
    action_probabilities: np.ndarray
    world_regrets: np.ndarray
    least_favorable_prior: np.ndarray


@dataclass(frozen=True)
class Decision:
    """Conditional probabilities of stopping with an action or buying a probe."""

    actions: np.ndarray
    queries: dict[str, float]


@dataclass(frozen=True)
class TreeResult:
    regret: float
    policy: dict[History, Decision]
    world_regrets: np.ndarray
    least_favorable_prior: np.ndarray
    terminal_probabilities: np.ndarray
    expected_queries: np.ndarray
    expected_costs: np.ndarray


def _array(values, name):
    try:
        raw = np.asarray(values)
        if np.iscomplexobj(raw):
            raise ValueError("complex numbers are not supported")
        result = np.asarray(raw, dtype=float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must contain real numbers") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains a non-finite value")
    return result


def _utilities(values):
    table = _array(values, "utilities")
    if table.ndim != 2 or min(table.shape) == 0:
        raise ValueError("utilities must be a nonempty world × action matrix")
    return table


def _reference(oracle, table):
    maxima = table.max(axis=1)
    if oracle is None:
        return maxima
    reference = _array(oracle, "oracle")
    if reference.shape != maxima.shape or np.any(reference < maxima):
        raise ValueError("oracle must have one value per world and dominate all terminal utilities")
    return reference


def _kernel(table, worlds):
    probs = _array(table, "channel")
    if probs.ndim != 2 or probs.shape[0] != worlds or probs.shape[1] == 0:
        raise ValueError("channel must be a world × nonempty observation probability matrix")
    totals = probs.sum(axis=1)
    if np.any(probs < 0) or not np.allclose(totals, 1, rtol=0, atol=1e-12):
        raise ValueError("channel entries must be nonnegative and each row must sum to one")
    return probs / totals[:, None]


def _lp(risk_columns, flow, rhs):
    # Last coordinate is the epigraph height. One world inequality per row.
    risks = np.column_stack(risk_columns)
    if not np.all(np.isfinite(risks)):
        raise ValueError("regret exceeds floating-point range; rescale the input utilities")
    # HiGHS treats very small constraint coefficients as zero. The policy must
    # not change merely because the team reports cents rather than dollars.
    scale = np.max(np.abs(risks))
    normalized = risks / scale if scale else risks
    upper = np.column_stack((normalized, -np.ones(risks.shape[0])))
    objective = np.zeros(upper.shape[1])
    objective[-1] = 1.
    result = linprog(objective, A_ub=upper, b_ub=np.zeros(upper.shape[0]),
                     A_eq=flow, b_eq=rhs,
                     bounds=[(0., None)] * len(risk_columns) + [(None, None)], method="highs",
                     options={"primal_feasibility_tolerance": 1e-10,
                              "dual_feasibility_tolerance": 1e-10})
    if not result.success:
        if result.status == 2:
            raise ValueError("no feasible policy satisfies the supplied probe budget and permissions")
        raise RuntimeError(f"minimax LP failed: {result.message}")
    realization = np.maximum(result.x[:-1], 0.)
    world_regrets = risks @ realization
    prior = np.maximum(-result.ineqlin.marginals, 0.)
    # A free epigraph height forces these dual weights to sum to one,
    # including games whose optimum is zero.
    return realization, world_regrets, prior / prior.sum()


def solve_matrix(utilities, *, oracle=None):
    """Return a minimax mixture of terminal actions and one least-favorable prior."""
    table = _utilities(utilities)
    regret = _reference(oracle, table)[:, None] - table
    flow = np.ones((1, table.shape[1] + 1))
    flow[0, -1] = 0
    mix, world_regrets, prior = _lp(regret.T, flow, [1.])
    return MatrixResult(float(max(world_regrets)), mix, world_regrets, prior)


def joint_channel(name, joint_probabilities):
    """Convert a joint response law [world, answer1, ..., answerN] to a probe.

    The returned kernel is exhausted after N reads of this named probe. Other
    probes do not affect its stream under this helper's model. Supply a kernel
    on full histories instead if outcomes of different probes are coupled.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("joint channel needs a nonempty probe name")
    table = _array(joint_probabilities, "joint_probabilities")
    if table.ndim < 2 or min(table.shape) < 1:
        raise ValueError("joint law needs a world axis and at least one nonempty observation axis")
    worlds = table.shape[0]
    totals = table.reshape(worlds, -1).sum(axis=1)
    if np.any(table < 0) or not np.allclose(totals, 1., rtol=0, atol=1e-12):
        raise ValueError("joint law must be nonnegative and sum to one for each world")
    table = (table.reshape(worlds, -1) / totals[:, None]).reshape(table.shape)

    def conditional(history):
        seen = tuple(answer for probe, answer in history if probe == name)
        if len(seen) >= table.ndim - 1:
            return None
        remaining = table[(slice(None), *seen)]
        weights = remaining.reshape(worlds, remaining.shape[1], -1).sum(axis=2)
        masses = weights.sum(axis=1, keepdims=True)
        # The convention on a zero-probability world/history has zero contribution.
        fallback = np.full(weights.shape, 1 / weights.shape[1])
        return np.divide(weights, masses, where=masses > 0, out=fallback)

    return conditional


def binary_channel_from_correlations(name, labels, error_rates, correlation_matrix,
                                     *, joint_error_law=None):
    """Read the same binary label with unequal error rates and dependent errors.

    Input correlations are Pearson correlations of binary *errors conditional on
    the label*, shared by all worlds. For at most two reads the margins suffice;
    for more reads supply the full binary error tensor, which is cross-checked.
    The i-th axis of that tensor is read i; a 1 means an error. This helper has
    a fixed order. For more general channels specify conditional public histories.
    """
    y = _array(labels, "labels")
    rates = _array(error_rates, "error_rates")
    corr = _array(correlation_matrix, "correlation_matrix")
    if y.ndim != 1 or not y.size or not np.all((y == 0) | (y == 1)):
        raise ValueError("labels must be a nonempty vector of zeroes and ones")
    if rates.ndim != 1 or not rates.size or np.any((rates <= 0) | (rates >= 1)):
        raise ValueError("error_rates must be a nonempty sequence with each rate in (0,1)")
    n = len(rates)
    if (corr.shape != (n, n) or np.any(np.abs(corr) > 1) or
            not np.allclose(corr, corr.T, atol=1e-12, rtol=0) or
            not np.allclose(np.diag(corr), 1, atol=1e-12, rtol=0)):
        raise ValueError("correlation_matrix must be symmetric with unit diagonal and entries in [-1,1]")
    sd = np.sqrt(rates * (1-rates))
    both = np.outer(rates, rates) + corr * np.outer(sd, sd)
    lower = np.maximum(0., rates[:, None] + rates[None, :] - 1)
    upper = np.minimum(rates[:, None], rates[None, :])
    if np.any(both < lower - 1e-14) or np.any(both > upper + 1e-14):
        raise ValueError("correlation is infeasible for these Bernoulli error marginals")
    if joint_error_law is not None:
        base = _array(joint_error_law, "joint_error_law")
        if base.shape != (2,) * n or np.any(base < 0) or abs(base.sum()-1.) > 1e-12:
            raise ValueError("joint_error_law must be a unit-mass nonnegative binary tensor")
        for i in range(n):
            for j in range(i, n):
                subset = [slice(None)] * n
                subset[i] = subset[j] = 1
                if abs(base[tuple(subset)].sum() - both[i, j]) > 1e-12:
                    raise ValueError("joint_error_law disagrees with error rates or correlations")
    elif n == 1:
        base = np.array([1-rates[0], rates[0]])
    elif n == 2:
        joint = np.clip(both[0, 1], lower[0, 1], upper[0, 1])
        base = np.maximum([[1-rates.sum()+joint, rates[1]-joint],
                           [rates[0]-joint, joint]], 0)
    else:
        raise ValueError("three or more reads require joint_error_law; pairwise correlations are insufficient")
    tables = [base if label == 0 else np.flip(base) for label in y]
    return joint_channel(name, tables)


def binary_pair_channel(name, labels, error_rate, rho):
    """Two equal-reliability reads; no third reading is specified by this model."""
    return binary_channel_from_correlations(name, labels, [error_rate, error_rate],
                                            [[1., rho], [rho, 1.]])


def solve_tree(utilities, probes, *, max_queries, min_queries=0, oracle=None,
               leaf_utilities: Callable[[History], object] | None = None):
    """Minimize worst-world regret on a finite tree of observations and decisions.

    A policy may stop with any terminal action at every history after min_queries,
    or buy an available probe until max_queries. World is fixed before the root.
    Any callable channel receives only public history (never the actual world).
    Rows of its returned table specify response laws for the solver, not a
    disclosure to the decision maker. Callable leaf_utilities can implement
    history-dependent fallback or learning; provide its full-information oracle
    explicitly. A policy stores decisions only where its own realization is positive.
    """
    table = _utilities(utilities)
    worlds, actions = table.shape
    for budget in (min_queries, max_queries):
        if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 0:
            raise ValueError("query limits must be nonnegative integers")
    if min_queries > max_queries:
        raise ValueError("min_queries cannot exceed max_queries")
    if not isinstance(probes, Mapping):
        raise ValueError("probes must map names to Probe objects")
    reference = _reference(oracle, table)
    if leaf_utilities is not None and (not callable(leaf_utilities) or oracle is None):
        raise ValueError("history-dependent utilities require a callable and an explicit world oracle")
    choices = {}
    for name, probe in probes.items():
        if not isinstance(name, str) or not name or not isinstance(probe, Probe):
            raise ValueError("probe mapping needs nonempty string keys and Probe values")
        price = _array(probe.cost, "probe cost")
        if price.ndim or price < 0:
            raise ValueError("probe cost must be a nonnegative scalar")
        kernel = probe.channel if callable(probe.channel) else _kernel(probe.channel, worlds)
        choices[name] = Probe(float(price), kernel)

    risk_columns = []
    row_indices, col_indices, coefficients = [], [], []
    nodes = []
    # likelihood excludes the decision maker's own randomization. Its realization
    # weight at a child is exactly the parent's weight on buying the chosen probe.
    pending = [((), None, np.ones(worlds))]
    while pending:
        history, parent_buy, likelihood = pending.pop()
        level = len(history)
        action_cols, query_cols = [], {}
        if level >= min_queries:
            local = table if leaf_utilities is None else _utilities(leaf_utilities(history))
            if local.shape != table.shape or np.any(local > reference[:, None]):
                raise ValueError("leaf utilities must match the table shape and be bounded by the oracle")
            for u in local.T:
                action_cols.append(len(risk_columns))
                risk_columns.append(likelihood * (reference - u))
        if level < max_queries:
            for name, probe in choices.items():
                channel = probe.channel
                if callable(channel):
                    conditional = channel(history)
                    if conditional is None:
                        continue
                    channel = _kernel(conditional, worlds)
                column = len(risk_columns)
                risk_columns.append(likelihood * probe.cost)
                query_cols[name] = column
                for answer, probs in enumerate(channel.T):
                    child_likelihood = likelihood * probs
                    if np.any(child_likelihood > 0):
                        pending.append((history + ((name, answer),), column, child_likelihood))
        departures = action_cols + list(query_cols.values())
        if not departures and parent_buy is None:
            raise ValueError("no action or probe is feasible at the root")
        row = len(nodes)
        row_indices.extend([row] * len(departures))
        col_indices.extend(departures)
        coefficients.extend([1.] * len(departures))
        if parent_buy is not None:
            row_indices.append(row)
            col_indices.append(parent_buy)
            coefficients.append(-1.)
        nodes.append((history, parent_buy, likelihood, action_cols, query_cols))

    flow = coo_matrix((coefficients, (row_indices, col_indices)),
                      shape=(len(nodes), len(risk_columns) + 1)).tocsr()
    rhs = np.zeros(len(nodes))
    rhs[0] = 1.
    realization, world_regrets, prior = _lp(risk_columns, flow, rhs)
    policy = {}
    terminal = np.zeros((worlds, actions))
    reads, costs = np.zeros(worlds), np.zeros(worlds)
    for history, parent_buy, likelihood, action_cols, query_cols in nodes:
        own_mass = 1. if parent_buy is None else realization[parent_buy]
        if own_mass <= 0:
            continue
        actions_chosen = np.zeros(actions)
        if action_cols:
            action_weight = realization[action_cols]
            actions_chosen = action_weight / own_mass
            terminal += likelihood[:, None] * action_weight
        purchases = {}
        for name, column in query_cols.items():
            weight = realization[column]
            purchases[name] = float(weight / own_mass)
            reads += likelihood * weight
            costs += likelihood * weight * choices[name].cost
        policy[history] = Decision(actions_chosen, purchases)
    return TreeResult(float(max(world_regrets)), policy, world_regrets, prior, terminal, reads, costs)
