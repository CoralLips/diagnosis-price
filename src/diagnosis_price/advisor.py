"""Price a calibrated binary diagnostic. Report precisely which policies are compared."""
from dataclasses import dataclass
from numbers import Integral

from .thresholds import CalibrationError, _equal, _finite, thresholds


@dataclass(frozen=True)
class Recommendation:
    regime: str
    scope: str
    guarantee: str
    k_high: float | None
    k_low_iid: float | None
    k_low_two: float | None
    mix_fraction: float | None
    purchase_fraction: float | None
    reason_zh: str
    reason_en: str
    detail: str = ""


def recommend_diagnosis(*, cost: float, accuracy: float | None = None,
                        a: float | None = None, b_rev: float | None = None,
                        fallback_premium: float | None = None, drift: float | None = None,
                        rho_err: float | None = None, iid: bool = False,
                        max_questions: int | None = 2, model_applies: bool = True) -> Recommendation:
    """Recommend a policy conditional on the calibrated four-world game.

    cost is the utility cost of one read. Convert seconds into utility first.
    accuracy is the correct-read probability, equal for either true fault and
    the two repeats. fallback_premium is safe utility minus blind-repair utility.
    a and b_rev are the positive and reversed repair magnitudes. Specifying
    a and drift alone asserts a zero-reversal calibration origin. iid=True
    explicitly asserts conditional independence at every allowed depth.
    rho_err describes the pair of error indicators conditional on the true
    label. Set model_applies=False for informative free context received after
    scheduling, probes that change the outcome, or evidence-dependent fallback
    payoffs. max_questions=None allows any integrable stopping time.
    """
    cost = _finite(cost, "cost")
    if cost < 0:
        raise ValueError("cost must be nonnegative")
    if max_questions is not None and (
        isinstance(max_questions, bool) or not isinstance(max_questions, Integral)
        or max_questions < 0
    ):
        raise ValueError("max_questions must be a nonnegative integer or None")
    if not isinstance(iid, bool) or not isinstance(model_applies, bool):
        raise ValueError("iid and model_applies must be explicit booleans")

    def uncalibrated(detail):
        return Recommendation("needs_calibration", "unidentified", "none",
                              None, None, None, None, None,
                              "先校准正反部署、读数信道与保底收益，再为这个场景报价。",
                              "Calibrate the deployment endpoints, reading channel, and fallback payoff first.",
                              detail)

    if not model_applies:
        return uncalibrated("The shared hidden deployment, pure-information probe, "
                            "or fixed-payoff fallback assumption is missing; solve the actual game.")
    try:
        a = _finite(a, "a")
        accuracy = _finite(accuracy, "accuracy")
        if not 0.5 < accuracy < 1:
            raise CalibrationError("symmetric reading accuracy must satisfy 0.5 < accuracy < 1")
        if b_rev is None and drift is not None:
            b_rev = a * (2 * _finite(drift, "drift") - 1)
        if iid and rho_err is not None and _finite(rho_err, "rho_err") != 0:
            raise CalibrationError("conditional IID conflicts with nonzero conditional error correlation")
        value = thresholds(a=a, b_rev=b_rev, r=2*accuracy-1, eta=fallback_premium,
                           drift=drift, rho_err=0.0 if rho_err is None else rho_err)
    except CalibrationError as exc:
        return uncalibrated(str(exc))

    two_known = iid or rho_err is not None
    low = value.k_low_two if two_known else None
    p = value.mix_fraction
    scope = ("at_most_one" if max_questions in (0, 1) else
             "at_most_two" if max_questions == 2 else
             "conditional_iid" if iid else "two_read_comparison_only")

    def result(regime, guarantee, fraction, zh, en, detail=""):
        return Recommendation(regime, scope, guarantee, value.k_high, value.k_low_iid,
                              low, p, fraction, zh, en, detail)

    if max_questions == 0:
        return result("fallback", "optimal", 0.0, "提问预算为零，直接采用校准过的保底行动。",
                      "With no reads available, use the calibrated fallback.")
    if max_questions != 1 and (not two_known or (max_questions != 2 and not iid)):
        detail = ("The first two error indicators need a joint law or conditional correlation."
                  if not two_known else
                  "Equal pairwise correlations leave higher joint error probabilities undetermined.")
        if low is not None and 0 < cost < low and not _equal(cost, low):
            detail += " A two-read agreement/fallback policy already beats the best one-read policy."
        return result("needs_calibration", "none", None,
                      "当前信道测量不足以给全部获准问数排序；补测联合回答，或明确限制为两问。",
                      "Measure joint answers for the available depth, or explicitly cap the decision at two reads.",
                      detail)
    if _equal(cost, value.k_high):
        return result("price_tie", "tie", None, "价格打平。直接保底和按给定比例问一次同分。",
                      "At the upper price, fallback ties the specified one-read allocation.")
    if cost > value.k_high:
        return result("fallback", "optimal", 0.0, "每问成本高于可取得的收益，直接保底。",
                      "The price per read exceeds its attainable value; use the fallback.")
    if cost == 0:
        detail = "Zero price is outside the open-price theorem; paid root fractions are not uniquely identified."
        return result("free_reads", "boundary", None, "读数免费，可以读取后忽略多余回答；门槛不指定唯一提问比例。",
                      "Free readings can be taken and ignored; the positive-price allocation is not unique.",
                      detail)
    if max_questions == 1 or (cost > low and not _equal(cost, low)):
        return result("sample_once", "optimal", p,
                      f"随机抽取 {p:.2%} 的对象各问一次，依回答修复，其余直接保底。",
                      f"Randomize {p:.2%} to one reading and repair according to it; use fallback for the rest.")
    if _equal(cost, low):
        return result("price_tie", "tie", p,
                      "价格打平。同样的分流比例下，一问修复和两问相冲保底同分。",
                      "At the lower price, one read ties two reads with fallback on disagreement.")
    capped = max_questions == 2
    return result("ask_twice_on_agreement", "optimal" if capped else "beats_best_one", p,
                  f"随机抽取 {p:.2%} 各问两次，一致时修复、冲突时核对既定保底是否仍适用；"
                  "若保底收益随证据改变，请按实际收益解序贯树。"
                  + ("" if capped else "继续追问仍可能更好。"),
                  f"Randomize {p:.2%} to two readings; repair on agreement and use the fixed fallback on conflict."
                  + ("" if capped else " Deeper policies can still improve on this witness."),
                  "An updated fallback whose reward depends on the readings requires history-specific payoffs.")
