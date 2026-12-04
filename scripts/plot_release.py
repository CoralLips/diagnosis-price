"""Generate both release figures and their numerical tables from the public API."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# Running this file directly in the source tree should also work before installing it.
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))
import numpy as np
from diagnosis_price import Probe, solve_matrix, solve_tree, thresholds
from warehouse_demo import car_decision

BLUE, GREEN, AMBER, CHARCOAL = "#225d8c", "#087862", "#a64924", "#3d4854"


def calculate():
    params = {"a": .4, "b_rev": .24, "r": .6, "eta": .06, "drift": .8}
    correlations = np.linspace(0, 1, 101)
    lower = [thresholds(**params, rho_err=x).k_low_two for x in correlations]
    upper = thresholds(**params).k_high

    labels = np.array([0, 0, 1, 1])
    magnitudes = np.array([.4, -.24, .4, -.24]) * (1 - 2*labels)
    reward = np.column_stack([np.full(4, .06), magnitudes, -magnitudes])
    kernel = np.array([[.8, .2], [.2, .8]])[labels]
    blind = solve_matrix(reward).regret
    prices = np.unique(np.r_[np.linspace(0, .25, 51), .0192, .18])
    warehouse = []
    for price in prices:
        probes = {"scan": Probe(price, kernel)}
        forced = solve_tree(reward, probes, min_queries=1, max_queries=1)
        one = solve_tree(reward, probes, max_queries=1)
        two = solve_tree(reward, probes, max_queries=2)
        # Independent direct calculation of the same design's minimax envelope.
        p = 5/12
        one_read = .24 + p*(.06+price)
        two_read = .24 + p*(.06*(1-.32)+2*price)
        if abs(two.regret-min(.34, one_read, two_read)) >= 1e-12:
            raise ValueError("Warehouse envelope differs from the analytic check")
        warehouse.append(dict(k=float(price), zero=blind, forced_one=forced.regret,
                              optional_one=one.regret, optional_two=two.regret))
    car = []
    for price in np.linspace(0, .35, 36):
        regret = car_decision(float(price))["worst_regret"]
        if not math.isclose(regret, min(2*price, .5), rel_tol=0, abs_tol=1e-12):
            raise ValueError("Car envelope differs from explicit full-check or fallback policies")
        car.append(dict(k=float(price), fallback=.5, confirm_both=float(2*price), optimum=regret))
    return {"warehouse_inputs": params, "conditional_correlations": correlations.tolist(),
            "second_read_crossing": lower, "first_read_crossing": upper,
            "warehouse": warehouse, "car": car,
            "car_match_counts_in_residual_state_order": [81, 2, 11, 1], "car_configurations": 81}


def style(fig, title, note):
    fig.suptitle(title, x=.035, ha="left", fontsize=17, fontweight="bold", color=CHARCOAL)
    fig.subplots_adjust(top=.77, bottom=.25, left=.095, right=.97, wspace=.43)
    fig.text(.035, .042, note, fontsize=9, color=CHARCOAL)


def save(fig, path, plt):
    fig.savefig(path, format="png", dpi=300, facecolor="white",
                metadata={"Software": "diagnosis_price 0.1.0"})
    plt.close(fig)


def plot(data, destination, plt):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "axes.titlepad": 12})
    fig, (main, detail) = plt.subplots(1, 2, figsize=(10.7, 4.65))
    style(fig, "How much is a second check worth?",
          "Four possible worlds. Per-check accuracy = 80%, fixed fallback premium = 0.06; "
          "at most two checks.\nAt a boundary adjacent policies tie. Correlation is between errors conditional on the true fault.")
    rho = data["conditional_correlations"]
    lo = data["second_read_crossing"]
    hi = data["first_read_crossing"]
    main.fill_between(rho, hi, .23, color="#dae1e8")
    main.fill_between(rho, lo, hi, color="#ddeaf4")
    main.fill_between(rho, 0, lo, color="#cbe8df")
    main.plot(rho, lo, color=GREEN, lw=2.5)
    main.axhline(hi, color=BLUE, lw=1.8)
    main.text(.03, .196, "Fallback for everyone", color=CHARCOAL)
    main.text(.03, .092, "Sample one check", color=BLUE)
    main.set(xlim=(0,1), ylim=(0,.23), xlabel="Error correlation", ylabel="Price per check")
    main.set_title("A. Two-check decision regions")
    detail.plot(rho,lo,color=GREEN,lw=2.6,label="Second-check crossing")
    detail.fill_between(rho,0,lo,color="#e0efe9")
    detail.text(.07,.004,"Buy two for the\nsampled cases",color=GREEN)
    detail.text(.51,.0148,"Buy one for the\nsampled cases",color=BLUE)
    for x,text,offset in [(0, "0.0192",(.05,.020)),(.8, "0.00384",(.58,.0079))]:
        y = lo[int(round(x*100))]
        detail.plot(x,y,"o",color=AMBER,clip_on=False)
        detail.annotate(text,xy=(x,y),xytext=offset,color=AMBER,
                        arrowprops={"arrowstyle":"-", "color":AMBER}, fontsize=9)
    detail.set(xlim=(0,1),ylim=(0,.022), xlabel="Error correlation",ylabel="Price per check")
    detail.set_title("B. Low-price region, enlarged")
    save(fig, destination/"threshold_regions.png", plt)

    fig, (wh, db) = plt.subplots(1, 2, figsize=(10.7, 4.65))
    style(fig, "Cost and worst-case regret",
          "Lower is better. The oracle knows the underlying world and pays no probe cost.\n"
          "Warehouse utilities are stipulated. Car payoffs use 81 SQL configurations with controlled faults and perfect field / operation checks.")
    rows = data["warehouse"]
    for key,label,color,linestyle in [
        ("forced_one","Always buy one",AMBER,":"),("zero","Fallback",CHARCOAL,"--"),
        ("optional_one","May buy one",BLUE,"--"),("optional_two","May buy up to two",GREEN,"-")]:
        wh.plot([r["k"] for r in rows],[r[key] for r in rows],color=color,
                linestyle=linestyle,lw=2 if key=="optional_two" else 1.5,label=label,
                zorder=4 if key=="optional_one" else 2)
    wh.axvline(.0192, color="#82908a", ls=":", lw=.8)
    wh.axvline(.18, color="#82908a", ls=":", lw=.8)
    wh.set(xlim=(0,.25),ylim=(.25,.53),xlabel="Price per scan",ylabel="Worst-case regret")
    wh.set_title("A. Warehouse, two rack labels")
    wh.legend(frameon=False,fontsize=8,loc="upper left")
    rows = data["car"]
    for key,label,color,linestyle in [("fallback","Defer for half credit",CHARCOAL,"--"),
                                      ("confirm_both","Check field and operation",BLUE,"--"),
                                      ("optimum","Optimal finite tree",GREEN,"-")]:
        db.plot([r["k"] for r in rows],[r[key] for r in rows],label=label,color=color,
                ls=linestyle,lw=2.5 if key=="optimum" else 1.5,zorder=3 if key!="optimum" else 2)
    db.scatter([.25],[.5],color=AMBER,s=30,zorder=5)
    db.annotate("Tie at 0.25",(.25,.5),(.19,.33),color=AMBER,fontsize=9,
                arrowprops={"arrowstyle":"-","color":AMBER})
    db.set(xlim=(0,.35),ylim=(0,.72),xlabel="Price per confirmation",ylabel="Worst-case regret")
    db.set_title("B. CoSQL car database")
    db.legend(frameon=False,fontsize=8,loc="upper left")
    save(fig, destination/"cost_regret_frontier.png", plt)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"assets")
    dest=parser.parse_args().output
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest,prefix=".mpl-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        values = calculate()
        plot(values,dest,plt)
        (dest/"figure_values.json").write_text(json.dumps(values, indent=2, allow_nan=False)+"\n",
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
