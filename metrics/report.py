"""Per-rule quality table on the demo dataset.

Run from the project root:  python -m metrics.report
"""
from __future__ import annotations

import pandas as pd

from generator.synth import generate
from metrics.evaluate import evaluate, ltv_proxy, truth_by_user
from rules.pandas_rules import RULES, exposure, flags, score_users


def build_report(seed: int = 42) -> pd.DataFrame:
    d = generate(seed=seed)
    scores = score_users(d)
    truth = truth_by_user(d, scores.index).to_numpy()
    expo = exposure(d).reindex(scores.index).fillna(0.0).to_numpy()
    ltv = ltv_proxy(d).reindex(scores.index).fillna(0.0).to_numpy()
    flg = flags(scores)

    rows = []
    for name, rule in RULES.items():
        o = evaluate(flg[name], truth, expo, ltv)
        rows.append(_row(name, rule.threshold, o))
    any_flag = flg.any(axis=1)
    rows.append(_row("ALL RULES (any flag)", float("nan"), evaluate(any_flag, truth, expo, ltv)))
    return pd.DataFrame(rows)


def _row(name, thr, o) -> dict:
    return {
        "rule": name,
        "threshold": thr,
        "flagged": o.flagged,
        "precision": round(o.precision, 3),
        "recall": round(o.recall, 3),
        "f1": round(o.f1, 3),
        "prevented_loss": round(o.prevented_loss, 0),
        "fp_cost": round(o.fp_cost, 0),
        "net_value": round(o.net_value, 0),
    }


if __name__ == "__main__":
    print(build_report().to_string(index=False))
