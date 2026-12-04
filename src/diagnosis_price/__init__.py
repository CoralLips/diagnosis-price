"""Minimax decision tools for pricing a diagnostic read."""
from .advisor import Recommendation, recommend_diagnosis
from .thresholds import CalibrationError, Thresholds, thresholds
from .solver import (
    Decision, MatrixResult, Probe, TreeResult, binary_channel_from_correlations,
    binary_pair_channel, joint_channel, solve_matrix, solve_tree,
)

__all__ = [
    "CalibrationError", "Thresholds", "thresholds", "Recommendation", "recommend_diagnosis",
    "Decision", "MatrixResult", "TreeResult", "Probe", "binary_channel_from_correlations",
    "binary_pair_channel", "joint_channel", "solve_matrix", "solve_tree",
]
