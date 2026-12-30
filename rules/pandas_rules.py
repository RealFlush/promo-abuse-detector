"""Eight promo / payment-abuse rules, implemented in pandas.

Every rule returns one score per account (0 = no signal). An account is flagged
when score >= threshold. Severity is 'high' at 2x threshold and 'medium' at 1x.
Expected loss for an account is its exposure: bonus granted plus cash withdrawn.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from generator.synth import Dataset

DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class Rule:
    name: str
    fn: Callable[[Dataset], pd.Series]
    threshold: float
    unit: str
    target: str  # fraud scheme the rule was designed to catch
    description: str


def _window_distinct(df: pd.DataFrame, key: str, ts: str, window: pd.Timedelta) -> np.ndarray:
    """Per row: number of distinct user_ids sharing `key` with `ts` within +/- window (inclusive)."""
    df = df.reset_index(drop=True)
    out = np.zeros(len(df))
    w = window.to_timedelta64()
    for _, g in df.groupby(key, sort=False):
        order = np.argsort(g[ts].to_numpy(), kind="stable")
        pos = g.index.to_numpy()[order]
        t = g[ts].to_numpy()[order]
        users = g["user_id"].to_numpy()[order]
        lo = np.searchsorted(t, t - w, side="left")
        hi = np.searchsorted(t, t + w, side="right")
        for i in range(len(t)):
            out[pos[i]] = len(set(users[lo[i]:hi[i]]))
    return out


# 1. device_cluster: accounts on one device claiming bonuses within 7 days of each other.
def device_cluster(d: Dataset) -> pd.Series:
    b = d.bonuses.merge(d.users[["user_id", "device_id"]], on="user_id")
    b = b.assign(score=_window_distinct(b, "device_id", "grant_ts", 7 * DAY))
    return b.groupby("user_id")["score"].max()


# 2. subnet_velocity: accounts on one /24 claiming bonuses within 48 hours.
def subnet_velocity(d: Dataset) -> pd.Series:
    b = d.bonuses.merge(d.users[["user_id", "ip_subnet"]], on="user_id")
    b = b.assign(score=_window_distinct(b, "ip_subnet", "grant_ts", 2 * DAY))
    return b.groupby("user_id")["score"].max()


# 3. wagering_ratio: bonus cashed out while completion is below 5% (score = 1 / completion).
def wagering_ratio(d: Dataset) -> pd.Series:
    w = d.transactions.loc[lambda x: x["type"] == "withdraw", ["user_id", "ts"]]
    b = d.bonuses.merge(w, on="user_id")
    b = b[b["ts"] > b["grant_ts"]]
    score = 1.0 / b["completed_ratio"].clip(lower=0.001)
    return score.groupby(b["user_id"]).max()


# 4. fast_cycle: deposit then withdrawal within 24h with stakes under ~10% of the deposit.
def fast_cycle(d: Dataset) -> pd.Series:
    t = d.transactions.sort_values(["user_id", "ts"])
    limit = np.timedelta64(24, "h")
    out: dict[str, float] = {}
    for uid, g in t.groupby("user_id", sort=False):
        types = g["type"].to_numpy()
        ts = g["ts"].to_numpy()
        amt = g["amount"].to_numpy()
        deps = np.flatnonzero(types == "deposit")
        best = 0.0
        for w in np.flatnonzero(types == "withdraw"):
            prev = deps[deps < w]
            if prev.size == 0:
                continue
            dep = prev[-1]
            if ts[w] - ts[dep] > limit:
                continue
            staked = amt[dep + 1:w][types[dep + 1:w] == "bet"].sum()
            best = max(best, amt[dep] / (staked + 1.0))
        if best > 0:
            out[uid] = best
    return pd.Series(out, dtype=float)


# 5. linked_opposites: pairs of accounts on one subnet placing near-equal stakes within 60s.
#    Proxy only: the schema has no market or selection field, so mirrored timing stands in for
#    opposite positions. A real feed would join on market id and side.
def linked_opposites(d: Dataset) -> pd.Series:
    bets = d.transactions.loc[lambda x: x["type"] == "bet", ["user_id", "ts", "amount"]]
    bets = bets.merge(d.users[["user_id", "ip_subnet"]], on="user_id")
    m = bets.merge(bets, on="ip_subnet", suffixes=("", "_o"))
    m = m[m["user_id"] != m["user_id_o"]]
    m = m[(m["ts"] - m["ts_o"]).abs() <= pd.Timedelta(seconds=60)]
    ratio = np.minimum(m["amount"], m["amount_o"]) / np.maximum(m["amount"], m["amount_o"])
    m = m[ratio >= 0.95]
    return m.groupby("user_id").size().astype(float)


# 6. method_switch: first withdrawal uses a method never used for deposits, after >= N deposits in 7 days.
def method_switch(d: Dataset) -> pd.Series:
    t = d.transactions
    dep = t.loc[t["type"] == "deposit", ["user_id", "ts", "method"]]
    first_wd = (t.loc[t["type"] == "withdraw"].sort_values("ts")
                .groupby("user_id").head(1)[["user_id", "ts", "method"]]
                .rename(columns={"ts": "wd_ts", "method": "wd_method"}))
    dep_methods = (dep.groupby("user_id")["method"].agg(set)
                   .rename("dep_methods").reset_index())
    wd = first_wd.merge(dep_methods, on="user_id", how="left")
    wd["switch"] = [m not in (s if isinstance(s, set) else set())
                    for m, s in zip(wd["wd_method"], wd["dep_methods"])]
    m = wd.merge(dep, on="user_id")
    m = m[(m["ts"] <= m["wd_ts"]) & (m["ts"] >= m["wd_ts"] - 7 * DAY)]
    counts = m.groupby("user_id").size().astype(float)
    switching = wd.loc[wd["switch"], "user_id"]
    return counts.reindex(switching).dropna()


# 7. promo_redeem_velocity: promo-coded transactions within any trailing 7-day window.
def promo_redeem_velocity(d: Dataset) -> pd.Series:
    p = d.transactions.loc[d.transactions["promo_code"].notna(), ["user_id", "ts"]]
    p = p.sort_values(["user_id", "ts"])
    w = (7 * DAY).to_timedelta64()
    out: dict[str, float] = {}
    for uid, g in p.groupby("user_id", sort=False):
        t = g["ts"].to_numpy()
        lo = np.searchsorted(t, t - w, side="left")
        hi = np.searchsorted(t, t, side="right")
        out[uid] = float((hi - lo).max())
    return pd.Series(out, dtype=float)


# 8. kyc_mismatch: cash withdrawn while the account is still KYC level 0 (score = money in units).
def kyc_mismatch(d: Dataset) -> pd.Series:
    w = d.transactions.loc[lambda x: x["type"] == "withdraw", ["user_id", "amount"]]
    w = w.merge(d.users[["user_id", "kyc_level"]], on="user_id")
    return w.loc[w["kyc_level"] == 0].groupby("user_id")["amount"].sum()


RULES: dict[str, Rule] = {r.name: r for r in [
    Rule("device_cluster", device_cluster, 3, "accounts on device", "device_ring",
         "3+ accounts on one device claim bonuses within 7 days"),
    Rule("subnet_velocity", subnet_velocity, 4, "accounts on subnet", "device_ring",
         "4+ accounts on one /24 claim bonuses within 48 hours"),
    Rule("wagering_ratio", wagering_ratio, 20, "1 / completion", "bonus_churn",
         "Bonus cashed out at under 5% wagering completion"),
    Rule("fast_cycle", fast_cycle, 10, "deposit / stakes", "fast_cycle",
         "Deposit withdrawn within 24h with stakes under 10% of deposit"),
    Rule("linked_opposites", linked_opposites, 3, "mirrored bet pairs", "linked_opposites",
         "Same-subnet accounts placing near-equal stakes within 60s"),
    Rule("method_switch", method_switch, 4, "deposits in 7 days", "method_switch",
         "Withdrawal to a method never used for deposits, after rapid deposits"),
    Rule("promo_redeem_velocity", promo_redeem_velocity, 3, "promo txs in 7 days", "device_ring",
         "3+ promo-coded transactions in any 7-day window"),
    Rule("kyc_mismatch", kyc_mismatch, 300, "money withdrawn at KYC 0", "method_switch",
         "Withdrawals while still unverified (KYC level 0)"),
]}


def score_users(d: Dataset, rules: list[str] | None = None) -> pd.DataFrame:
    """Accounts x rules matrix of scores; 0 where a rule has no signal."""
    names = rules or list(RULES)
    out = pd.DataFrame(index=pd.Index(d.users["user_id"], name="user_id"))
    for n in names:
        out[n] = RULES[n].fn(d).reindex(out.index).fillna(0.0).astype(float)
    return out


def flags(scores: pd.DataFrame, thresholds: dict[str, float] | None = None) -> pd.DataFrame:
    thresholds = thresholds or {}
    cols = {}
    for n in scores.columns:
        thr = thresholds.get(n, RULES[n].threshold)
        cols[n] = (scores[n] > 0) & (scores[n] >= thr)
    return pd.DataFrame(cols, index=scores.index)


def severity(score: pd.Series | np.ndarray, threshold: float) -> np.ndarray:
    s = np.asarray(score, dtype=float)
    return np.where(s >= 2 * threshold, "high", np.where(s >= threshold, "medium", "none"))


def exposure(d: Dataset) -> pd.Series:
    """Money at risk per account: bonus granted plus cash withdrawn."""
    bonus = d.bonuses.groupby("user_id")["amount"].sum()
    cash = d.transactions.loc[d.transactions["type"] == "withdraw"].groupby("user_id")["amount"].sum()
    return bonus.add(cash, fill_value=0.0)
