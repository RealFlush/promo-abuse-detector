"""Risk-language evaluation.

Precision, recall and F1 against ground truth. Prevented loss is the exposure of
flagged true-fraud accounts. FP cost is the lifetime-value proxy of flagged good
accounts. The trade-off curve is prevented loss minus FP cost, swept over threshold.

All arrays passed in must be aligned to the same account order.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from generator.synth import Dataset

LTV_MARGIN = 0.05  # assumed house margin on annualised stakes (a proxy, not a forecast)


@dataclass(frozen=True)
class Outcome:
    flagged: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    prevented_loss: float
    fp_cost: float

    @property
    def net_value(self) -> float:
        return self.prevented_loss - self.fp_cost


def truth_by_user(d: Dataset, index: pd.Index) -> pd.Series | None:
    """True where an account belongs to an injected fraud scheme; None if no labels."""
    if d.labels is None:
        return None
    fraud = d.labels.set_index("user_id")["scheme"].ne("none")
    return fraud.reindex(index).fillna(False).astype(bool)


def ltv_proxy(d: Dataset, margin: float = LTV_MARGIN) -> pd.Series:
    """Annualised house margin on each account's stakes: what a good customer is worth."""
    tx = d.transactions
    days = max((tx["ts"].max() - tx["ts"].min()).days, 1)
    stakes = tx.loc[tx["type"] == "bet"].groupby("user_id")["amount"].sum()
    return stakes * (365.0 / days) * margin


def evaluate(flagged, truth, exposure, ltv) -> Outcome:
    f = np.asarray(flagged, dtype=bool)
    t = np.asarray(truth, dtype=bool)
    e = np.asarray(exposure, dtype=float)
    lv = np.asarray(ltv, dtype=float)
    tp = int((f & t).sum())
    fp = int((f & ~t).sum())
    fn = int((~f & t).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Outcome(
        flagged=int(f.sum()), tp=tp, fp=fp, fn=fn,
        precision=precision, recall=recall, f1=f1,
        prevented_loss=float(e[f & t].sum()),
        fp_cost=float(lv[f & ~t].sum()),
    )


def sweep(score: pd.Series, truth, exposure, ltv, grid) -> pd.DataFrame:
    """Outcome at each threshold in grid (the risk-appetite curve)."""
    s = score.to_numpy(dtype=float)
    rows = []
    for thr in grid:
        flagged = (s > 0) & (s >= thr)
        o = evaluate(flagged, truth, exposure, ltv)
        rows.append({"threshold": float(thr), **asdict(o), "net_value": o.net_value})
    return pd.DataFrame(rows)
