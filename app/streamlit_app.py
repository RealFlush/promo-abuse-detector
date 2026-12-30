"""Promo & payment-abuse detector: Streamlit dashboard.

Run from the project root:  streamlit run app/streamlit_app.py
All data is synthetic. Upload your own CSVs in the same schema, or use the demo set.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from generator.synth import Dataset, generate  # noqa: E402
from metrics.evaluate import evaluate, ltv_proxy, sweep, truth_by_user  # noqa: E402
from rules.pandas_rules import RULES, exposure, flags, score_users, severity  # noqa: E402

REQUIRED = {
    "users": ["user_id", "reg_ts", "country", "device_id", "ip_subnet", "kyc_level"],
    "transactions": ["tx_id", "user_id", "ts", "type", "amount", "method", "promo_code"],
    "bonuses": ["user_id", "grant_ts", "amount", "wagering_req", "completed_ratio"],
}
PAGES = ["Upload", "Overview", "Rule explorer", "Case drill-down", "Trade-off curve"]


@dataclass
class Context:
    truth: np.ndarray | None
    expo: np.ndarray
    ltv: np.ndarray


def read_uploads(users_f, tx_f, bon_f, labels_f) -> Dataset:
    frames = {}
    for name, f in [("users", users_f), ("transactions", tx_f), ("bonuses", bon_f)]:
        df = pd.read_csv(f)
        missing = [c for c in REQUIRED[name] if c not in df.columns]
        if missing:
            raise ValueError(f"{name}.csv is missing columns: {', '.join(missing)}")
        frames[name] = df
    frames["users"]["reg_ts"] = pd.to_datetime(frames["users"]["reg_ts"])
    frames["transactions"]["ts"] = pd.to_datetime(frames["transactions"]["ts"])
    frames["bonuses"]["grant_ts"] = pd.to_datetime(frames["bonuses"]["grant_ts"])
    labels = None
    if labels_f is not None:
        labels = pd.read_csv(labels_f)
        if not {"user_id", "scheme"} <= set(labels.columns):
            raise ValueError("labels.csv needs columns user_id, scheme")
    return Dataset(labels=labels, **frames)


def load(d: Dataset) -> None:
    with st.spinner("Scoring rules..."):
        st.session_state["data"] = d
        st.session_state["scores"] = score_users(d)
        st.session_state["thr"] = {n: r.threshold for n, r in RULES.items()}


def context(d: Dataset, scores: pd.DataFrame) -> Context:
    truth = truth_by_user(d, scores.index)
    return Context(
        truth=None if truth is None else truth.to_numpy(),
        expo=exposure(d).reindex(scores.index).fillna(0.0).to_numpy(),
        ltv=ltv_proxy(d).reindex(scores.index).fillna(0.0).to_numpy(),
    )


def page_upload() -> None:
    st.header("1 · Data")
    st.caption("Synthetic data only. Columns must match the schema in the README.")
    if st.button("Load demo dataset (≈3k accounts, ≈55k transactions, with ground-truth labels)"):
        load(generate(seed=42))
        st.success("Demo dataset loaded.")
    c1, c2, c3, c4 = st.columns(4)
    users_f = c1.file_uploader("users.csv", type="csv")
    tx_f = c2.file_uploader("transactions.csv", type="csv")
    bon_f = c3.file_uploader("bonuses.csv", type="csv")
    labels_f = c4.file_uploader("labels.csv (optional)", type="csv")
    if st.button("Load uploaded files"):
        if not (users_f and tx_f and bon_f):
            st.error("Upload users, transactions and bonuses.")
        else:
            try:
                load(read_uploads(users_f, tx_f, bon_f, labels_f))
                st.success("Uploaded data loaded.")
            except ValueError as e:
                st.error(str(e))
    if "data" in st.session_state:
        d = st.session_state["data"]
        st.write(f"Loaded: {len(d.users):,} accounts, {len(d.transactions):,} transactions, "
                 f"{len(d.bonuses):,} bonuses, labels: {'yes' if d.labels is not None else 'no'}.")


def page_overview(d: Dataset, scores: pd.DataFrame, thr: dict) -> None:
    ctx = context(d, scores)
    flg = flags(scores, thr)
    any_flag = flg.any(axis=1).to_numpy()
    st.header("2 · Overview")
    c = st.columns(4)
    c[0].metric("Accounts", f"{len(scores):,}")
    c[1].metric("Flagged accounts", f"{int(any_flag.sum()):,}")
    c[2].metric("Alerts (rule hits)", f"{int(flg.to_numpy().sum()):,}")
    c[3].metric("Exposure on flagged accounts", f"{ctx.expo[any_flag].sum():,.0f}")

    if ctx.truth is not None:
        o = evaluate(any_flag, ctx.truth, ctx.expo, ctx.ltv)
        c = st.columns(3)
        c[0].metric("Prevented loss (ground truth)", f"{o.prevented_loss:,.0f}")
        c[1].metric("FP cost (LTV proxy)", f"{o.fp_cost:,.0f}")
        c[2].metric("Net value", f"{o.net_value:,.0f}")

    rows = []
    for name, rule in RULES.items():
        f = flg[name].to_numpy()
        row = {"rule": name, "threshold": thr[name], "unit": rule.unit,
               "flagged": int(f.sum()), "exposure": round(float(ctx.expo[f].sum()), 0)}
        if ctx.truth is not None:
            o = evaluate(f, ctx.truth, ctx.expo, ctx.ltv)
            row |= {"precision": round(o.precision, 3), "recall": round(o.recall, 3),
                    "f1": round(o.f1, 3)}
        rows.append(row)
    st.dataframe(pd.DataFrame(rows))
    if ctx.truth is None:
        st.info("No labels loaded: precision, recall and prevented loss are hidden.")


def page_rule_explorer(d: Dataset, scores: pd.DataFrame, thr: dict) -> None:
    ctx = context(d, scores)
    st.header("3 · Rule explorer")
    name = st.selectbox("Rule", list(RULES), format_func=lambda n: f"{n}: {RULES[n].description}")
    rule = RULES[name]
    s = scores[name]
    hi = float(max(s.max(), rule.threshold * 2, 1.0))
    thr[name] = st.slider(f"Threshold ({rule.unit})", min_value=0.0, max_value=hi,
                          value=float(min(thr[name], hi)), step=hi / 200)

    f = ((s > 0) & (s >= thr[name])).to_numpy()
    if ctx.truth is not None:
        o = evaluate(f, ctx.truth, ctx.expo, ctx.ltv)
        c = st.columns(5)
        c[0].metric("Flagged", f"{o.flagged:,}")
        c[1].metric("Precision", f"{o.precision:.2f}")
        c[2].metric("Recall", f"{o.recall:.2f}")
        c[3].metric("F1", f"{o.f1:.2f}")
        c[4].metric("Net value", f"{o.net_value:,.0f}")
    else:
        st.metric("Flagged", f"{int(f.sum()):,}")

    view = pd.DataFrame({
        "user_id": s.index,
        "score": s.to_numpy().round(2),
        "severity": severity(s.to_numpy(), thr[name]),
        "exposure": ctx.expo.round(0),
    })[f]
    if d.labels is not None:
        scheme = d.labels.set_index("user_id")["scheme"]
        view["label"] = view["user_id"].map(scheme)
    st.caption("Top 200 flagged accounts by score")
    st.dataframe(view.sort_values("score", ascending=False).head(200))


def page_case(d: Dataset, scores: pd.DataFrame, thr: dict) -> None:
    st.header("4 · Case drill-down")
    flagged_ids = list(scores.index[flags(scores, thr).any(axis=1)])
    options = flagged_ids or list(scores.index)
    uid = st.selectbox("Account (flagged first)", options)
    user = d.users.set_index("user_id").loc[uid]
    st.subheader(uid)
    st.write(f"Country {user['country']} · KYC {int(user['kyc_level'])} · "
             f"device {user['device_id']} · subnet {user['ip_subnet']} · "
             f"registered {pd.Timestamp(user['reg_ts']):%Y-%m-%d}")

    st.markdown("**Rule scores**")
    st.dataframe(pd.DataFrame({
        "score": scores.loc[uid].round(2),
        "threshold": pd.Series(thr).round(2),
        "flagged": (scores.loc[uid] > 0) & (scores.loc[uid] >= pd.Series(thr)),
    }))

    st.markdown("**Linked accounts (same device or subnet)**")
    linked = d.users[(d.users["device_id"] == user["device_id"])
                     | (d.users["ip_subnet"] == user["ip_subnet"])]
    st.dataframe(linked[["user_id", "country", "device_id", "ip_subnet", "kyc_level"]])

    st.markdown("**Timeline**")
    cols = ["ts", "type", "amount", "method", "promo_code"]
    tx = d.transactions.loc[d.transactions["user_id"] == uid, cols]
    bn = (d.bonuses.loc[d.bonuses["user_id"] == uid, ["grant_ts", "amount"]]
          .rename(columns={"grant_ts": "ts"})
          .assign(type="bonus_grant", method=None, promo_code=None)[cols])
    timeline = pd.concat([tx, bn]).sort_values("ts")
    st.dataframe(timeline, hide_index=True)


def page_tradeoff(d: Dataset, scores: pd.DataFrame, thr: dict) -> None:
    ctx = context(d, scores)
    st.header("5 · Trade-off curve")
    if ctx.truth is None:
        st.warning("The trade-off curve needs ground-truth labels. Use the demo set or upload labels.csv.")
        return
    name = st.selectbox("Rule", list(RULES), key="tradeoff_rule",
                        format_func=lambda n: f"{n}: {RULES[n].description}")
    s = scores[name]
    hi = float(max(s.max(), RULES[name].threshold * 2, 1.0))
    curve = sweep(s, ctx.truth, ctx.expo, ctx.ltv, np.linspace(0, hi, 80))
    st.line_chart(curve.set_index("threshold")[["prevented_loss", "fp_cost", "net_value"]])

    thr[name] = st.slider("Risk appetite → threshold", min_value=0.0, max_value=hi,
                          value=float(min(thr[name], hi)), step=hi / 200)
    o = evaluate((s > 0).to_numpy() & (s >= thr[name]).to_numpy(), ctx.truth, ctx.expo, ctx.ltv)
    best = curve.loc[curve["net_value"].idxmax()]
    c = st.columns(4)
    c[0].metric("Prevented loss", f"{o.prevented_loss:,.0f}")
    c[1].metric("FP cost", f"{o.fp_cost:,.0f}")
    c[2].metric("Net value", f"{o.net_value:,.0f}")
    c[3].metric("Best threshold on curve", f"{best['threshold']:.2f}",
                help=f"Net value {best['net_value']:,.0f}")
    st.caption("FP cost uses an LTV proxy (house margin on annualised stakes). "
               "Prevented loss uses ground-truth exposure, so it is an upper bound.")


def main() -> None:
    st.set_page_config(page_title="Promo abuse detector", layout="wide")
    st.title("Promo & payment-abuse detector")
    st.sidebar.caption("Synthetic data only. Portfolio case.")
    page = st.sidebar.radio("Page", PAGES)
    if page == "Upload":
        page_upload()
        return
    if "data" not in st.session_state:
        st.info("Load data on the Upload page first.")
        return
    d, scores, thr = st.session_state["data"], st.session_state["scores"], st.session_state["thr"]
    {
        "Overview": page_overview,
        "Rule explorer": page_rule_explorer,
        "Case drill-down": page_case,
        "Trade-off curve": page_tradeoff,
    }[page](d, scores, thr)


main()
