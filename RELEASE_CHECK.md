# diagnosis_price 0.1.0 — release check

**PASS.** The candidate installed offline from a clean 18,382-byte pure-Python wheel, ran the console entry point, and passed the complete suite against the installed modules. Independent clean builds produced identical bytes. [Wheel](release/diagnosis_price-0.1.0-py3-none-any.whl) · [Verification receipt and payload inventory](release/verification.json)

| Gate | Observed result |
|---|---|
| Source tests | **167 passed**, zero skipped or failed. The 161 inherited cases and five source modules are unchanged from Wave 4. |
| Fresh-wheel tests | **167 passed**, zero skipped or failed. The test runner asserted that its import came from the isolated installation. |
| Six release regressions | Executed the five-line snippet from each README, shifted world-specific utility reporting origins, permuted observation codes, reconciled regret to terminal payoff and actual spend, and added a dominated action. |
| CLI | The installed executable selected `sample_once` at k=0.045, with purchase fraction 5/12. |
| Database witness | Read-only SQLite returned 8, 3, 24.8, 8; input file SHA-256 was identical before and after. |
| Updated fallback | With two checks and evidence-dependent shortlists, the four-bin example attained worst-case regret 0.234. |
| Build and payload | Two independent builds in empty directories produced SHA-256 `a8f0bc1b5d755a30351b64a0154cb166ad01db5513cca06572fa7c8db81e3d9c`. The archive contained exactly five source modules and six metadata/license files. Runtime dependencies are NumPy and SciPy. No transcript, corpus, database, screenshot or raw participant record is bundled. |
| Figures | Both PNGs regenerated at 3,210 × 1,395 pixels and 300 dpi; both images and the plotted numeric table matched the included assets byte for byte. Numerical LP frontiers matched the independent design formulas to within 10⁻¹² at every plotted point. |
| Licensing and citation | MIT license included. Both READMEs name Paper 3 and reserve its persistent identifier for a verified public record. |

## Run the check

Execute `python -B verify_release.py` from this directory with the release extras installed. For the author's checkout the full command from the project root is `work/research/.venv/Scripts/python.exe -B work/paper3-core/wave5/diagnosis_price_release/verify_release.py`. To check a different local copy of the CoSQL car database, append `--database /path/to/car_1.sqlite`. Without that file, the standalone verification still runs the aggregate database example.

The release run used Python 3.11.0rc2, NumPy 2.4.6, SciPy 1.17.1, pytest 9.2.0, Matplotlib 3.11.2, Pillow 13.0.0, setuptools 84.2.1 and wheel 0.48.0 on Windows. SHA checks for rendered figures and builds refer to this toolchain. The source declares Python ≥3.10; this check exercised the stated interpreter. The script uses no index, stages the build and installation within the release workspace, and requires results to match the shipped receipt on repeat runs.

The chart with two price thresholds uses a four-world, two-read design. The car chart uses a different finite problem in which the checks target distinct fault dimensions. Their numerical results are decision benchmarks under specified payoffs; neither chart estimates the effect of asking a question in a live deployment.
