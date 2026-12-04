"""Run two worked decisions. Pass --database to verify the SQL witness on CoSQL."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from diagnosis_price import recommend_diagnosis
from diagnosis_price.solver import Probe, solve_tree


def warehouse():
    # Fixing the speaker or listener can help at the original warehouse and
    # hurt after reassignment. Utilities and costs are stipulated, not surveys.
    rows = []
    for price in (0.01, 0.045, 0.20):
        policy = recommend_diagnosis(cost=price, accuracy=0.8, a=0.4, b_rev=0.24,
                                     fallback_premium=0.06, drift=0.8, iid=True,
                                     max_questions=2)
        rows.append({"price": price, **asdict(policy)})
    return rows


def sql_witness(database):
    # MIN Accelerate is the intended operation. Each value is calculated on
    # the same eligible rows; string placeholders in numeric fields are omitted.
    def is_number(value):
        try:
            return int(math.isfinite(float(value)))
        except (TypeError, ValueError, OverflowError):
            return 0

    uri = Path(database).resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        db.create_function("is_number", 1, is_number, deterministic=True)
        return list(db.execute("""
            SELECT MIN(CAST(Accelerate AS REAL)), MIN(CAST(Cylinders AS REAL)),
                   MAX(CAST(Accelerate AS REAL)), MAX(CAST(Cylinders AS REAL))
            FROM cars_data WHERE is_number(Accelerate) AND is_number(Cylinders)
        """).fetchone())


def car_decision(price):
    # Aggregate scalar matches from 81 real car_1 query configurations:
    # neither, field only, operation only, both still in error after repair.
    match = np.array([81, 2, 11, 1]) / 81
    rewards = np.array([[*match[np.bitwise_xor(world, np.arange(4))], .5]
                        for world in range(4)])
    # Each perfect probe measures a distinct fixed bit. Allow stopping at any node.
    probes = {name: Probe(price, np.eye(2)[[(world >> bit) & 1 for world in range(4)]])
              for bit, name in enumerate(("field", "operation"))}
    result = solve_tree(rewards, probes, max_queries=2)
    return {"price": price, "worst_regret": result.regret,
            "expected_questions_by_world": result.expected_queries.tolist(),
            "initial_fallback_probability": float(result.policy[()].actions[-1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, help="path to the optional local car_1.sqlite")
    args = parser.parse_args()
    result = {"warehouse": warehouse(),
              "car": {"evaluation": "81 aggregate SQL configurations; injected faults, fallback=.5",
                      "decisions": [car_decision(k) for k in (.20, .25, .30)]}}
    if args.database is not None:
        result["car"]["executed_scalar_values"] = sql_witness(args.database)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
