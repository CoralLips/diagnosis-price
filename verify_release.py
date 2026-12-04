"""Build and test the release offline. All temporary writes stay under this checkout."""
import argparse
from email.parser import BytesParser
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
WHEEL = "diagnosis_price-0.1.0-py3-none-any.whl"
ASSETS = ("threshold_regions.png", "cost_regret_frontier.png", "figure_values.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def call(command, cwd, env):
    p = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        raise RuntimeError(p.stdout+"\n"+p.stderr)
    return p.stdout


def environment(stage):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONHASHSEED="0",
               PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               PYTEST_ADDOPTS="-p no:cacheprovider", PIP_NO_INDEX="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_CACHE_DIR="1",
               SOURCE_DATE_EPOCH="1609459200", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               TMP=str(stage), TEMP=str(stage), TMPDIR=str(stage))
    return env


def dependency_search():
    # In the author's offline checkout pytest and wheel are installed in a
    # neighbouring virtualenv. Developer installations use .[release] directly.
    if all(importlib.util.find_spec(k) is not None for k in ("pytest","wheel","setuptools")):
        return "", ""
    for p in ROOT.parents:
        site = p / "ask-or-act" / ".venv" / "Lib" / "site-packages"
        if all((site/name).is_dir() for name in ("pytest","wheel","setuptools")):
            return str(site), str(site)
    raise RuntimeError("Install the release extra (.[release]) to supply offline build/test tools.")


def pytest_suite(suite, import_path, fallback, env):
    # Prefer the interpreter's numerical libraries to the fallback's dependencies.
    search = [str(import_path), sysconfig.get_path("purelib"), fallback]
    test_env = {**env, "PYTHONPATH":os.pathsep.join(v for v in search if v)}
    output = call([sys.executable, "-B", "-m", "pytest", "-q"], suite, test_env)
    summary = output.strip().splitlines()[-1]
    count = re.fullmatch(r"(\d+) passed(?:, \d+ warnings?)? in [\d.]+s.*", summary)
    if count is None or int(count[1]) < 165:
        raise RuntimeError("Expected at least 165 tests, all passing: "+summary)
    return int(count[1])


def build(stage, tag, env):
    source = stage / tag / "source"
    source.mkdir(parents=True)
    for name in ("pyproject.toml","README.md","LICENSE"):
        shutil.copy2(ROOT/name, source/name)
    shutil.copytree(ROOT/"src", source/"src", ignore=shutil.ignore_patterns("*.egg-info","__pycache__","*.pyc"))
    destination = stage / tag / "wheel"
    call([sys.executable,"-B","-m","pip","wheel","--no-build-isolation","--no-deps",
          "-w",str(destination),"."],source,env)
    file, = destination.glob("*.whl")
    if file.name != WHEEL:
        raise ValueError(f"Unexpected wheel name {file.name}")
    return file


def inspect_wheel(file):
    with zipfile.ZipFile(file) as archive:
        members = set(archive.namelist())
        meta_dir = "diagnosis_price-0.1.0.dist-info/"
        metadata = BytesParser().parsebytes(archive.read(meta_dir+"METADATA"))
        runtime = sorted(d for d in metadata.get_all("Requires-Dist",[]) if ";" not in d)
        source_names = {"diagnosis_price/"+p.name for p in (ROOT/"src"/"diagnosis_price").glob("*.py")}
        wheel_names = members - {m for m in members if m.startswith(meta_dir)}
        allowed_metadata={"METADATA","WHEEL","RECORD","entry_points.txt","top_level.txt","LICENSE","licenses/LICENSE"}
        if wheel_names != source_names or any(m[len(meta_dir):] not in allowed_metadata for m in members-wheel_names):
            raise RuntimeError("Wheel contains unexpected files")
        if (metadata["Name"] != "diagnosis-price" or metadata["Version"] != "0.1.0" or
            not any(m.startswith(meta_dir) and m.endswith("/LICENSE") for m in members) or
            len(runtime)!=2 or {r.split(">=")[0].strip() for r in runtime} != {"numpy","scipy"}):
            raise RuntimeError("Wheel metadata/license/runtime mismatch")
        for name in wheel_names:
            if archive.read(name) != (ROOT/"src"/name).read_bytes():
                raise RuntimeError(f"Shipped module differs from tested source: {name}")
    return sorted(members),runtime


def verify_figures(stage, env):
    from PIL import Image
    generated = stage/"assets"
    call([sys.executable,"-B",str(ROOT/"scripts"/"plot_release.py"),"--output",str(generated)],stage,env)
    info = {}
    for name in ASSETS:
        pinned, rebuilt = ROOT/"assets"/name, generated/name
        if sha(pinned) != sha(rebuilt):
            raise RuntimeError(f"Release figure/table differs: {name}. Byte checks need the recorded environment.")
        if name.endswith(".png"):
            with Image.open(pinned) as pic:
                if any(abs(v-300)>.01 for v in pic.info["dpi"]):
                    raise RuntimeError(f"Wrong resolution: {name}")
                info[name] = {"sha256":sha(pinned),"size_px":list(pic.size),"dpi":list(pic.info["dpi"])}
                pic.verify()
        else:
            info[name] = {"sha256":sha(pinned)}
    return info


def verify(database):
    from importlib.metadata import version
    destination = ROOT / "release"
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".verify-",dir=ROOT) as scratch:
        stage = Path(scratch)
        env = environment(stage)
        build_fallback,test_fallback = dependency_search()
        build_env = env if not build_fallback else {**env,"PYTHONPATH":build_fallback}
        source_count = pytest_suite(ROOT, ROOT/"src", test_fallback,env)
        assets = verify_figures(stage, env)
        first = build(stage,"build1",build_env)
        second = build(stage,"build2",build_env)
        if sha(first) != sha(second):
            raise RuntimeError("Two clean wheel builds differ")
        files,runtime = inspect_wheel(first)
        installed = stage/"target"
        call([sys.executable,"-B","-m","pip","install","--no-index","--no-deps",
              "--target",str(installed),str(first)],stage,build_env)
        testdir = stage/"suite"
        for name in ("tests","examples"):
            shutil.copytree(ROOT/name,testdir/name,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        for name in ("README.md","README_CN.md"):
            shutil.copy2(ROOT/name,testdir/name)
        # This scratch directory lives under the checkout. Stop pytest from
        # walking up to its pyproject.toml (which would add checkout/src).
        (testdir/"pytest.ini").write_text("[pytest]\ntestpaths=tests\naddopts=-p no:cacheprovider\n",encoding="utf-8")
        (testdir/"conftest.py").write_text(
            "from pathlib import Path\nimport diagnosis_price\n"
            "assert Path(diagnosis_price.__file__).resolve().is_relative_to(Path(__file__).resolve().parent.parent/'target')\n",
            encoding="utf-8")
        isolated = {**env,"PYTHONPATH":str(installed)}
        location = Path(call([sys.executable,"-B","-c","import diagnosis_price;print(diagnosis_price.__file__)"],
                             stage,isolated).strip()).resolve()
        if not location.is_relative_to(installed):
            raise RuntimeError("Installed smoke test resolved the source tree")
        installed_count = pytest_suite(testdir,installed,test_fallback,env)
        if source_count != installed_count:
            raise RuntimeError("Wheel test collection differs from source")
        executable,=installed.rglob("diagnosis-price.exe" if os.name=="nt" else "diagnosis-price")
        advice = json.loads(call([str(executable),"--cost",".045","--accuracy",".8","--a",".4",
                                  "--b-rev",".24","--fallback-premium",".06","--drift",".8","--iid"],
                                 stage,isolated))
        car_command = [sys.executable,"-B",str(testdir/"examples"/"warehouse_demo.py")]
        db_hash = None
        if database is not None:
            db_hash = sha(database)
            car_command.extend(["--database",str(database.resolve())])
        demos = json.loads(call(car_command,stage,isolated))
        updated = json.loads(call([sys.executable,"-B",str(testdir/"examples"/"updated_fallback.py")],stage,isolated))
        if (advice["regime"] != "sample_once" or abs(advice["purchase_fraction"]-5/12)>=1e-12 or
            updated["closed_form_route"]!="needs_calibration"):
            raise RuntimeError("Installed entry point/examples failed")
        if database and (db_hash != sha(database) or demos["car"]["executed_scalar_values"] != [8.,3.,24.8,8.]):
            raise RuntimeError("Read-only SQL witness differs")
        record = dict(version="0.1.0",wheel=first.name,sha256=sha(first),payload=files,runtime=runtime,
                      source_tests=source_count,installed_tests=installed_count,assets=assets,
                      sql_witness=demos["car"].get("executed_scalar_values"),database_sha256=db_hash,
                      quickstart=advice["regime"],updated_fallback=updated["optimal_with_stopping_regret"],
                      python=platform.python_version(),libs={k:version(k) for k in ("numpy","scipy","matplotlib","pillow")})
        receipt=destination/"verification.json"
        if receipt.exists():
            previous=json.loads(receipt.read_bytes())
            for key in ("wheel","sha256","source_tests","installed_tests","assets"):
                if record[key]!=previous[key]:
                    raise RuntimeError(f"{key} differs from shipped receipt")
        shutil.copy2(first,destination/first.name)
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--database",type=Path,help="read-only car_1.sqlite to check the SQL example")
    args=p.parse_args()
    local=ROOT.parent.parent/"data"/"cosql"/"car_1.sqlite"
    database=args.database if args.database is not None else (local if local.is_file() else None)
    record=verify(database)
    receipt=ROOT/"release"/"verification.json"
    receipt.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(f"PASS: {record['source_tests']} source and {record['installed_tests']} wheel tests; two identical builds; both 300 dpi figures reproduced.")


if __name__=="__main__":
    main()
