"""Small, orientation-symmetric adjustments to UKAB market probabilities.

All coefficients are deviations from the clipped raw market forecast.
Fitting minimizes mean logistic loss plus penalty times squared coefficient
norm. Probabilities are clipped to [0.0001, 0.9999] before taking log-odds.

offset_linear has two coefficients: standalone log-odds minus market
log-odds (0 to 0.85), and signed Elo scaled by 170 points and clipped to
+/-3 (coefficient +/-0.6). Missing Elo contributes zero.

quality_gate has four coefficients (each 0 to 0.85). The standalone
log-odds blend weight averages them with weights proportional to one,
squared probability disagreement, market uncertainty (4p(1-p)), and poor quote
quality. Poor quality is the mean of spread and age / (age + 60 minutes).
Nonfinite spread and age each contribute a neutral 0.5. This method uses
the standalone forecast as its only alternative to the market.

market_curve has two coefficients for market log-odds and signed quadratic
curvature. Bounds keep the calibration monotone on the clipped domain.
A missing standalone forecast contributes zero disagreement and residual.
"""

import numpy as np
from scipy.optimize import minimize

_EPS = 0.0001
_BOUNDS = {
    "offset_linear": ((0.0, -0.6), (0.85, 0.6)),
    "quality_gate": ((0.0,) * 4, (0.85,) * 4),
    "market_curve": ((-0.35, -0.05), (0.5, 0.2)),
}


def _array(values, name, shape=None):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or (shape is not None and values.shape != shape):
        raise ValueError(f"{name} must be a one-dimensional array of the expected length")
    return values


def _logit(p):
    return np.log(p) - np.log1p(-p)


def _sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def _design(kind, market, standalone, elo, spread, age):
    if kind not in _BOUNDS:
        raise ValueError(f"Unknown method: {kind}")
    market = _array(market, "market")
    standalone = _array(standalone, "standalone", market.shape)
    elo = _array(elo, "elo", market.shape)
    spread = _array(spread, "spread", market.shape)
    age = _array(age, "age", market.shape)
    if not np.all(np.isfinite(market) & (market >= 0) & (market <= 1)):
        raise ValueError("market must contain finite probabilities in [0, 1]")
    market = np.clip(market, _EPS, 1 - _EPS)
    offset = _logit(market)

    if kind == "market_curve":
        return offset, np.column_stack((offset, offset * np.abs(offset) / 3))

    standalone = np.where(np.isfinite(standalone), standalone, market)
    standalone = np.clip(standalone, _EPS, 1 - _EPS)
    residual = _logit(standalone) - offset
    if kind == "offset_linear":
        margin = np.where(np.isfinite(elo), elo, 0.0)
        return offset, np.column_stack((residual, np.clip(margin / 170, -3, 3)))

    spread = np.where(np.isfinite(spread), np.clip(spread, 0, 1), 0.5)
    age = np.where(np.isfinite(age), np.maximum(age, 0), 60.0)
    poor_quality = (spread + (1 - 1 / (1 + age / 60))) / 2
    gate = np.column_stack(
        (
            np.ones_like(market),
            (standalone - market) ** 2,
            4 * market * (1 - market),
            poor_quality,
        )
    )
    gate /= gate.sum(axis=1, keepdims=True)
    return offset, residual[:, None] * gate


def fit(kind, y, market, standalone, elo, spread, age, penalty) -> np.ndarray:
    """Fit bounded logistic adjustments to binary labels."""
    offset, design = _design(kind, market, standalone, elo, spread, age)
    y = _array(y, "y", offset.shape)
    if not y.size or not np.all((y == 0) | (y == 1)):
        raise ValueError("y must contain at least one label and only zeros and ones")
    penalty = float(penalty)
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be finite and nonnegative")
    lower, upper = _BOUNDS[kind]

    def objective(coef):
        margin = offset + design @ coef
        loss = np.mean(np.logaddexp(0, margin) - y * margin) + penalty * (coef @ coef)
        gradient = design.T @ (_sigmoid(margin) - y) / len(y) + 2 * penalty * coef
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(lower, upper, strict=True)),
        options={"ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Market correction fit failed for {kind}: {result.message}")
    return result.x


def predict(kind, coef, market, standalone, elo, spread, age) -> np.ndarray:
    """Return one probability per row using coefficients in fit order."""
    offset, design = _design(kind, market, standalone, elo, spread, age)
    coef = _array(coef, "coef", (design.shape[1],))
    lower, upper = _BOUNDS[kind]
    if not np.all((coef >= lower) & (coef <= upper)):
        raise ValueError("coef must lie within the fitted bounds")
    return _sigmoid(offset + design @ coef)
