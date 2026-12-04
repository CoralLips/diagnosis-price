"""JSON command-line adapter for recommend_diagnosis."""
import argparse
from dataclasses import asdict
import json

from .advisor import recommend_diagnosis


def _budget(text):
    if text == "unlimited":
        return None
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use a nonnegative integer or 'unlimited'") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("budget must be nonnegative")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description="Price a calibrated binary diagnostic; emit JSON.")
    parser.add_argument("--cost", type=float, required=True, help="utility cost per reading")
    parser.add_argument("--accuracy", type=float, help="conditional accuracy, equal for both labels")
    parser.add_argument("--a", type=float, help="positive deployment repair magnitude")
    parser.add_argument("--b-rev", type=float, help="reversed deployment repair magnitude")
    parser.add_argument("--fallback-premium", type=float, help="fallback utility minus blind repair")
    parser.add_argument("--drift", type=float, help="Delta, valid for zero-reversal calibration origin")
    parser.add_argument("--rho-err", type=float, help="conditional correlation of the two binary errors")
    parser.add_argument("--iid", action="store_true", help="assert reading errors are conditionally IID")
    parser.add_argument("--max-questions", type=_budget, default=2,
                        help="integer budget or 'unlimited' (default: 2)")
    parser.add_argument("--outside-model", dest="model_applies", action="store_false",
                        help="request calibration for a scenario outside the canonical game")
    args = parser.parse_args(argv)
    try:
        result = recommend_diagnosis(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
