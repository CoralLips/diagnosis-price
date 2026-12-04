import importlib.util
from pathlib import Path

import pytest


def load_demo():
    name = Path(__file__).resolve().parents[1] / "examples" / "warehouse_demo.py"
    spec = importlib.util.spec_from_file_location("warehouse_demo", name)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    return demo


def test_warehouse_three_actions_at_specified_prices():
    rows = load_demo().warehouse()
    assert [row["regime"] for row in rows] == ["ask_twice_on_agreement", "sample_once", "fallback"]
    assert rows[1]["purchase_fraction"] == pytest.approx(5/12, abs=1e-13)


@pytest.mark.parametrize("price,questions,risk", [(.20,2,.4),(.30,0,.5)])
def test_car_confirms_both_or_defers(price, questions, risk):
    decision = load_demo().car_decision(price)
    assert decision["worst_regret"] == pytest.approx(risk, abs=1e-13)
    assert decision["expected_questions_by_world"] == pytest.approx([questions]*4, abs=1e-13)


def test_car_boundary_accepts_either_optimal_allocation():
    decision = load_demo().car_decision(.25)
    assert decision["worst_regret"] == pytest.approx(.5, abs=1e-13)
