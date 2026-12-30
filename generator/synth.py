"""Synthetic promo / payment-abuse dataset.

All data is generated here: no customer, bookmaker or employer data.
Five fraud schemes are injected with ground-truth labels. The rest are legitimate
users with noise, including benign look-alikes (a household sharing one device,
a normal fast withdrawal) so that the cost of false positives is measurable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WINDOW_START = pd.Timestamp("2026-01-01")
WINDOW_END = pd.Timestamp("2026-11-30")
COUNTRIES = ["KZ", "RU", "UZ", "GE", "AM", "KG"]
DEPOSIT_METHODS = ["card", "bank_transfer", "ewallet"]
FRAUD_SCHEMES = ("device_ring", "bonus_churn", "fast_cycle", "linked_opposites", "method_switch")
LEGIT = "none"


@dataclass(frozen=True)
class Dataset:
    users: pd.DataFrame
    transactions: pd.DataFrame
    bonuses: pd.DataFrame
    labels: pd.DataFrame | None = None  # user_id, scheme; 'none' = legitimate


class _Builder:
    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.users: list[dict] = []
        self.txs: list[dict] = []
        self.bonuses: list[dict] = []
        self.labels: list[dict] = []
        self._n_dev = 0

    # ---- primitives -------------------------------------------------------
    def ts_between(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.Timestamp:
        span = (end - start).total_seconds()
        return start + pd.Timedelta(seconds=float(self.rng.uniform(0, span)))

    def new_device(self) -> str:
        self._n_dev += 1
        return f"D{self._n_dev:06d}"

    def subnet(self) -> str:
        a, b = self.rng.integers(0, 40), self.rng.integers(0, 125)
        return f"10.{a}.{b}.0/24"

    def add_user(self, reg_ts, *, kyc, scheme=LEGIT, device_id=None, subnet=None) -> str:
        uid = f"U{len(self.users):05d}"
        self.users.append(dict(
            user_id=uid,
            reg_ts=reg_ts,
            country=str(self.rng.choice(COUNTRIES)),
            device_id=device_id or self.new_device(),
            ip_subnet=subnet or self.subnet(),
            kyc_level=int(kyc),
        ))
        self.labels.append(dict(user_id=uid, scheme=scheme))
        return uid

    def tx(self, uid, ts, type_, amount, method=None, promo=None) -> None:
        self.txs.append(dict(user_id=uid, ts=ts, type=type_,
                             amount=round(float(amount), 2), method=method, promo_code=promo))

    def bonus(self, uid, grant_ts, amount, wagering_req, completed_ratio) -> None:
        self.bonuses.append(dict(user_id=uid, grant_ts=grant_ts, amount=float(amount),
                                 wagering_req=float(wagering_req),
                                 completed_ratio=round(float(completed_ratio), 3)))

    # ---- legitimate population --------------------------------------------
    def legit_user(self, reg_ts: pd.Timestamp) -> None:
        rng = self.rng
        uid = self.add_user(reg_ts, kyc=rng.choice([0, 1, 2], p=[0.2, 0.5, 0.3]))
        for _ in range(int(rng.integers(1, 4))):
            self.tx(uid, self.ts_between(reg_ts, WINDOW_END), "deposit", rng.integers(20, 300),
                    method=str(rng.choice(DEPOSIT_METHODS)))
        for _ in range(int(rng.integers(2, 16))):
            ts = self.ts_between(reg_ts, WINDOW_END)
            stake = rng.uniform(2, 50)
            self.tx(uid, ts, "bet", stake)
            self.tx(uid, ts + pd.Timedelta(hours=float(rng.uniform(1, 48))), "settle",
                    stake * rng.uniform(0, 2))
        if rng.random() < 0.30:
            self.tx(uid, self.ts_between(reg_ts, WINDOW_END), "withdraw",
                    rng.uniform(20, 150), method="card")
        if rng.random() < 0.12:  # ordinary welcome-promo user
            ts = self.ts_between(reg_ts, WINDOW_END)
            self.tx(uid, ts, "deposit", 100, method="card", promo="WELCOME100")
            self.bonus(uid, ts + pd.Timedelta(hours=1), 100, rng.choice([10, 15, 20]),
                       rng.uniform(0.2, 1.0))
        if rng.random() < 0.03:  # benign fast withdrawal: most of the deposit was played
            d0 = self.ts_between(reg_ts, WINDOW_END - pd.Timedelta(days=1))
            self.tx(uid, d0, "deposit", 200, method="card")
            for k in range(4):
                self.tx(uid, d0 + pd.Timedelta(hours=k + 1), "bet", 40)
            self.tx(uid, d0 + pd.Timedelta(hours=10), "withdraw", 150, method="card")

    def household_pair(self) -> None:
        """Two real people on one family tablet. Benign look-alike of a device ring."""
        rng = self.rng
        reg = self.ts_between(WINDOW_START, WINDOW_END - pd.Timedelta(days=30))
        dev, subnet = self.new_device(), self.subnet()
        grant = reg + pd.Timedelta(days=2)
        for _ in range(2):
            uid = self.add_user(reg, kyc=1, device_id=dev, subnet=subnet)
            self.tx(uid, reg + pd.Timedelta(hours=1), "deposit", 50, method="card", promo="RELOAD25")
            self.bonus(uid, grant, 25, 5, rng.uniform(0.2, 1.0))

    # ---- fraud schemes ----------------------------------------------------
    def device_ring(self, n_rings: int = 8, size: int = 4) -> None:
        """(1) Multi-account ring: shared device and subnet, farming promo bonuses."""
        rng = self.rng
        for _ in range(n_rings):
            dev, subnet = self.new_device(), self.subnet()
            base = self.ts_between(WINDOW_START, WINDOW_END - pd.Timedelta(days=30))
            for _ in range(size):
                reg = base + pd.Timedelta(hours=float(rng.uniform(0, 20)))
                uid = self.add_user(reg, kyc=0, scheme="device_ring", device_id=dev, subnet=subnet)
                grant = reg + pd.Timedelta(hours=float(rng.uniform(20, 30)))
                for k in range(3):
                    self.tx(uid, grant - pd.Timedelta(hours=k * 6 + 1), "deposit", 20,
                            method="ewallet", promo="FREEBET50")
                self.bonus(uid, grant, 50, 5, rng.uniform(0.2, 0.6))
                self.tx(uid, grant + pd.Timedelta(hours=2), "bet", 10)
                self.tx(uid, grant + pd.Timedelta(hours=3), "withdraw", 80, method="ewallet")

    def bonus_churn(self, n: int = 60) -> None:
        """(2) Minimal wagering, then cash out the bonus."""
        rng = self.rng
        for _ in range(n):
            reg = self.ts_between(WINDOW_START, WINDOW_END - pd.Timedelta(days=10))
            uid = self.add_user(reg, kyc=1, scheme="bonus_churn")
            self.tx(uid, reg, "deposit", 100, method="card", promo="WELCOME100")
            grant = reg + pd.Timedelta(hours=1)
            self.bonus(uid, grant, 100, 1, rng.uniform(0.02, 0.04))
            self.tx(uid, grant + pd.Timedelta(hours=1), "bet", 2)
            self.tx(uid, grant + pd.Timedelta(hours=2), "bet", 2)
            self.tx(uid, grant + pd.Timedelta(days=float(rng.uniform(1, 5))), "withdraw", 180,
                    method="card")

    def fast_cycle(self, n: int = 50) -> None:
        """(3) Deposit, almost no play, withdraw within a day (payment risk)."""
        rng = self.rng
        for _ in range(n):
            reg = self.ts_between(WINDOW_START, WINDOW_END - pd.Timedelta(days=10))
            uid = self.add_user(reg, kyc=1, scheme="fast_cycle")
            d0 = self.ts_between(WINDOW_START, WINDOW_END - pd.Timedelta(days=2))
            self.tx(uid, d0, "deposit", 500, method="card")
            for k in range(3):
                self.tx(uid, d0 + pd.Timedelta(hours=k + 1), "bet", 8)
            self.tx(uid, d0 + pd.Timedelta(hours=float(rng.uniform(4, 20))), "withdraw", 470,
                    method="card")

    def linked_opposites(self, n_groups: int = 10, size: int = 3, n_events: int = 15) -> None:
        """(4) Linked accounts on one subnet placing mirrored stakes seconds apart."""
        rng = self.rng
        for _ in range(n_groups):
            subnet = self.subnet()
            uids = []
            for _ in range(size):
                reg = WINDOW_START + pd.Timedelta(days=float(rng.uniform(0, 30)))
                uid = self.add_user(reg, kyc=1, scheme="linked_opposites", subnet=subnet)
                self.tx(uid, reg, "deposit", 500, method="card")
                uids.append(uid)
            for _ in range(n_events):
                t0 = self.ts_between(WINDOW_START, WINDOW_END - pd.Timedelta(days=1))
                stake = rng.uniform(20, 60)
                for uid in uids:
                    ts = t0 + pd.Timedelta(seconds=float(rng.uniform(0, 30)))
                    self.tx(uid, ts, "bet", stake * rng.uniform(0.97, 1.0))

    def method_switch(self, n: int = 40) -> None:
        """(5) Rapid deposits by card, then a large withdrawal to a new method (chargeback risk)."""
        for _ in range(n):
            reg = self.ts_between(WINDOW_START, WINDOW_END - pd.Timedelta(days=10))
            uid = self.add_user(reg, kyc=0, scheme="method_switch")
            for k in range(5):
                self.tx(uid, reg + pd.Timedelta(hours=12 * k), "deposit", 80, method="card")
            self.tx(uid, reg + pd.Timedelta(days=4), "withdraw", 350, method="crypto")


def generate(seed: int = 42, n_legit: int = 2700, n_household_pairs: int = 40) -> Dataset:
    """Deterministic synthetic dataset: about 3k accounts and 55k transactions."""
    b = _Builder(seed)
    for _ in range(n_legit):
        b.legit_user(b.ts_between(WINDOW_START, WINDOW_END - pd.Timedelta(days=5)))
    for _ in range(n_household_pairs):
        b.household_pair()
    b.device_ring()
    b.bonus_churn()
    b.fast_cycle()
    b.linked_opposites()
    b.method_switch()

    users = pd.DataFrame(b.users)
    labels = pd.DataFrame(b.labels)
    txs = pd.DataFrame(b.txs).sort_values("ts", kind="stable").reset_index(drop=True)
    txs.insert(0, "tx_id", [f"T{i:07d}" for i in range(len(txs))])
    bonuses = pd.DataFrame(b.bonuses).sort_values(["user_id", "grant_ts"]).reset_index(drop=True)
    return Dataset(users=users, transactions=txs, bonuses=bonuses, labels=labels)
