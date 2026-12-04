"""Closed forms for two hidden fault labels and two attainable deployment endpoints.

The good and reversed endpoints have repair advantages +a and -b_rev.
eta is the fixed fallback's advantage over random blind repair. r is the
signed reliability of a symmetric binary reading: r = 2 * accuracy - 1.
All advantages and prices have the same utility unit.
"""
from dataclasses import dataclass
import math
from numbers import Real


class CalibrationError(ValueError):
    """The supplied measurements do not define the stated open price regime."""


@dataclass(frozen=True)
class Thresholds:
    k_high: float
    k_low_iid: float
    k_low_two: float
    mix_fraction: float


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise CalibrationError(f"{name} must be a finite real number")
    return float(value)


def _equal(x, y):
    """Treat the last eight floating-point units as a numerical boundary."""
    return abs(x - y) <= 8 * max(math.ulp(x), math.ulp(y))


def thresholds(*, a: float, b_rev: float, r: float, eta: float,
               drift: float | None = None, rho_err: float = 0.0) -> Thresholds:
    """Price two votes with equal accuracy and conditional error correlation.

    If drift is supplied, it is the radius Delta from a zero-reversal
    calibration task: b_rev must equal a * (2*Delta - 1). Omit drift when
    the actual signed deployment endpoints have been measured directly.
    k_high compares one read versus no reads. For >2 reads the region
    boundaries require conditional IID; rho_err=0 alone does not imply IID.
    mix_fraction is the single-read middle-price purchase fraction or
    the reachable two-read comparison fraction, not an unconditional
    prescription for the cheapest unrestricted game.
    """
    a, b_rev, r, eta, rho_err = (
        _finite(x, name) for x, name in
        ((a, "a"), (b_rev, "b_rev"), (r, "r"), (eta, "eta"), (rho_err, "rho_err"))
    )
    if not 0 < r < 1:
        raise CalibrationError("r = 2 * accuracy - 1 must be strictly between 0 and 1")
    if not a > b_rev > eta > 0 or _equal(a, b_rev) or _equal(b_rev, eta):
        raise CalibrationError("the open regime requires a > b_rev > eta > 0")

    # Using a ratio avoids overflow in a + b_rev at large utility scales.
    ratio = b_rev / a
    z_target = (1 - ratio) / (1 + ratio)
    if drift is not None:
        drift = _finite(drift, "drift")
        critical = 1 / (1 + r)
        if not critical < drift < 1 or _equal(drift, critical):
            raise CalibrationError("zero-origin drift must satisfy 1/(1+r) < drift < 1")
        if not _equal(drift, (1 + ratio) / 2):
            raise CalibrationError("zero-origin drift requires b_rev = a * (2*drift - 1); "
                                   "omit drift if using measured endpoint magnitudes")
        z_target = (1 - drift) / drift
    if not 0 < z_target < r or _equal(z_target, r):
        raise CalibrationError("the high-reversal regime requires 0 < (a-b_rev)/(a+b_rev) < r")

    # Frechet bound for two Bernoulli error indicators of equal mean (1-r)/2.
    minimum_rho = -(1 - r) / (1 + r)
    if rho_err < minimum_rho and not _equal(rho_err, minimum_rho):
        raise CalibrationError(f"rho_err is infeasible for this accuracy; minimum is {minimum_rho:g}")
    if rho_err > 1:
        raise CalibrationError("rho_err must be at most 1")
    low_iid = eta * ((1 - r) * (1 + r) / 2)
    low_two = low_iid * (1 - max(minimum_rho, rho_err))
    high = a * r - eta
    if not low_iid < high or _equal(low_iid, high):
        raise CalibrationError("no open IID middle-price interval: require k_low_iid < k_high")
    if not low_two < high or _equal(low_two, high):
        raise CalibrationError("no open two-read middle-price interval: require k_low_two < k_high")
    return Thresholds(high, low_iid, low_two, z_target / r)
