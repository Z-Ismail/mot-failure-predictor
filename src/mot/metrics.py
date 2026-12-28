"""How good a set of risks is, in terms a garage would care about."""

import numpy as np


def top_tenth(failed: np.ndarray, risk: np.ndarray) -> float:
    """Share of the riskiest tenth that really failed."""
    size = max(1, len(risk) // 10)
    riskiest = np.argsort(-risk, kind="stable")[:size]
    return float(failed[riskiest].mean())


def calibration(failed: np.ndarray, risk: np.ndarray, bins: int = 10) -> list[dict]:
    """Predicted against actual, for ten equal steps of risk."""
    step = np.clip((risk * bins).astype(int), 0, bins - 1)
    out = []
    for b in range(bins):
        here = step == b
        if here.any():
            out.append(
                {
                    "risk_from": b / bins,
                    "cars": int(here.sum()),
                    "predicted": float(risk[here].mean()),
                    "actual": float(failed[here].mean()),
                }
            )
    return out


def summary(failed: np.ndarray, risk: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import log_loss, roc_auc_score

    return {
        "tests": float(len(failed)),
        "fail_rate": float(failed.mean()),
        "mean_risk": float(risk.mean()),
        "top_tenth": top_tenth(failed, risk),
        "auc": float(roc_auc_score(failed, risk)),
        "log_loss": float(log_loss(failed, risk)),
    }
