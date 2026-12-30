"""Tests: generator determinism, injected schemes are caught, SQL and pandas agree."""
import numpy as np
import pandas as pd
import pytest

from generator.synth import FRAUD_SCHEMES, generate
from metrics.evaluate import truth_by_user
from rules.pandas_rules import RULES, flags, score_users
from rules.sql_rules import SQL_RULES, run_sql_rule


@pytest.fixture(scope="module")
def data():
    return generate(seed=42)


@pytest.fixture(scope="module")
def scores(data):
    return score_users(data)


@pytest.fixture(scope="module")
def scheme(data):
    return data.labels.set_index("user_id")["scheme"].reindex(data.users["user_id"]).to_numpy()


def test_generator_is_deterministic():
    a = generate(seed=7, n_legit=200, n_household_pairs=5)
    b = generate(seed=7, n_legit=200, n_household_pairs=5)
    pd.testing.assert_frame_equal(a.users, b.users)
    pd.testing.assert_frame_equal(a.transactions, b.transactions)
    pd.testing.assert_frame_equal(a.bonuses, b.bonuses)
    pd.testing.assert_frame_equal(a.labels, b.labels)


def test_generator_shape_and_labels(data):
    assert data.users["user_id"].is_unique
    assert 2_900 <= len(data.users) <= 3_100
    assert 30_000 <= len(data.transactions) <= 100_000
    assert set(FRAUD_SCHEMES) <= set(data.labels["scheme"])
    assert data.transactions["tx_id"].is_unique


def _recall(scheme, flagged_mask, target):
    members = scheme == target
    return float(flagged_mask[members].mean())


def test_device_ring_caught_by_device_cluster(scores, scheme):
    f = flags(scores)["device_cluster"].to_numpy()
    assert _recall(scheme, f, "device_ring") >= 0.9
    # household pairs share a device but stay below the threshold of 3 accounts
    assert not f[scheme == "none"].any()


def test_bonus_churn_caught_by_wagering_ratio(scores, scheme):
    f = flags(scores)["wagering_ratio"].to_numpy()
    assert _recall(scheme, f, "bonus_churn") >= 0.95


def test_fast_cycle_caught_by_fast_cycle(scores, scheme):
    f = flags(scores)["fast_cycle"].to_numpy()
    assert _recall(scheme, f, "fast_cycle") >= 0.9


def test_linked_opposites_caught(scores, scheme):
    f = flags(scores)["linked_opposites"].to_numpy()
    assert _recall(scheme, f, "linked_opposites") >= 0.9


def test_method_switch_caught(scores, scheme):
    f = flags(scores)["method_switch"].to_numpy()
    assert _recall(scheme, f, "method_switch") >= 0.9


def test_legit_false_positives_are_bounded(scores, scheme):
    # benign look-alikes must not swamp the alert queue
    legit = scheme == "none"
    fp_rate = flags(scores)[list(RULES)].to_numpy()[legit].any(axis=1).mean()
    assert fp_rate < 0.05


@pytest.mark.parametrize("name", SQL_RULES)
def test_sql_matches_pandas(data, scores, name):
    sql = run_sql_rule(name, data).reindex(scores.index).fillna(0.0).to_numpy()
    pdv = scores[name].to_numpy()
    np.testing.assert_allclose(sql, pdv, rtol=1e-9, atol=1e-9)


def test_truth_alignment(data, scores):
    truth = truth_by_user(data, scores.index)
    assert truth.index.equals(scores.index)
    assert truth.sum() > 0
