import numpy as np, bank

def test_sql_matches_pandas():
    df, _, t = bank.load()
    assert df.txns.sum() == len(t)
    assert np.isclose(df.spend.sum(), t.amount.sum())

def test_no_target_in_features():
    assert "churned" not in bank.FEATURES

def test_two_prop_test():
    d, p, ci = bank.two_prop_test(100, 1000, 100, 1000)
    assert d == 0 and np.isclose(p, 1) and ci[0] < 0 < ci[1]

def test_sample_size_grows_for_smaller_effect():
    assert bank.sample_size(0.2, 0.18) > bank.sample_size(0.2, 0.15)
