import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
import diagnosis_price


def run(*extra):
    args = [sys.executable, "-B", "-m", "diagnosis_price.cli", *extra]
    src = str(Path(diagnosis_price.__file__).resolve().parent.parent)
    pythonpath = os.pathsep.join(filter(None, (src, os.environ.get("PYTHONPATH"))))
    env = {**os.environ, "PYTHONIOENCODING":"utf-8", "PYTHONPATH":pythonpath}
    return subprocess.run(args, env=env, capture_output=True, text=True, encoding="utf-8", check=False)


BASE = ["--a",".40","--b-rev",".24","--accuracy",".8","--fallback-premium",".06","--drift",".80"]


def test_cli_emits_bilingual_parseable_json():
    p = run(*BASE,"--cost",".045","--iid","--max-questions","unlimited")
    assert p.returncode == 0, p.stderr
    d = json.loads(p.stdout)
    assert d["regime"] == "sample_once"
    assert "抽取" in d["reason_zh"] and "one reading" in d["reason_en"]


def test_cli_unknown_channel_reports_calibration_status():
    p = run(*BASE,"--cost",".02")
    assert p.returncode == 0
    assert json.loads(p.stdout)["regime"] == "needs_calibration"


def test_cli_pair_only_and_correlation():
    p = run(*BASE, "--cost",".01","--rho-err",".5","--max-questions","2")
    assert p.returncode == 0
    assert json.loads(p.stdout)["k_low_two"] == pytest.approx(.0096)


def test_cli_incomplete_calibration_is_machine_readable():
    p = run("--cost",".2")
    assert p.returncode == 0
    assert json.loads(p.stdout)["regime"] == "needs_calibration"


@pytest.mark.parametrize("options", [
    ["--cost","-1"], ["--cost",".1","--max-questions","negative"],
    ["--cost",".1","--max-questions","-1"], [],
])
def test_cli_invalid_syntax_or_budget_reports_error(options):
    p = run(*options)
    assert p.returncode == 2 and "error" in p.stderr
