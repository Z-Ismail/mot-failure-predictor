"""How good a set of risks is, in terms a garage would care about."""

import numpy as np


def chance(score: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-score))


def level_shift(failed: np.ndarray, score: np.ndarray) -> float:
    """What to add to every score so that the average risk equals the share that failed."""
    score, target = score.astype(np.float64), float(failed.mean())
    low, high = -5.0, 5.0
    for _ in range(50):
        middle = (low + high) / 2
        if chance(score + middle).mean() > target:
            high = middle
        else:
            low = middle
    return (low + high) / 2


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


def best_guesses(failed_on: np.ndarray, risks: np.ndarray) -> dict[str, float]:
    """For cars that failed: how often the likeliest areas were among the real reasons.

    Both inputs have a row per car and a column per area.
    """
    any_fault = failed_on.any(axis=1)
    order = np.argsort(-risks[any_fault], axis=1, kind="stable")[:, :2]
    hits = np.take_along_axis(failed_on[any_fault], order, axis=1) > 0
    return {
        "cars": int(any_fault.sum()),
        "best_guess": float(hits[:, 0].mean()),
        "best_two": float(hits.any(axis=1).mean()),
    }


def calibration_error(failed: np.ndarray, risk: np.ndarray) -> float:
    """Expected calibration error: the average gap between predicted and actual, over ten bins."""
    bins = calibration(failed, risk)
    return sum(b["cars"] * abs(b["predicted"] - b["actual"]) for b in bins) / len(risk)


def summary(failed: np.ndarray, risk: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    rate, top = float(failed.mean()), top_tenth(failed, risk)
    return {
        "tests": float(len(failed)),
        "fail_rate": rate,
        "mean_risk": float(risk.mean()),
        "top_tenth": top,
        "lift_top_tenth": top / rate,
        "auc": float(roc_auc_score(failed, risk)),
        "pr_auc": float(average_precision_score(failed, risk)),
        "log_loss": float(log_loss(failed, risk)),
        "brier": float(np.mean((risk - failed) ** 2, dtype=np.float64)),
        "calibration_error": calibration_error(failed, risk),
    }
