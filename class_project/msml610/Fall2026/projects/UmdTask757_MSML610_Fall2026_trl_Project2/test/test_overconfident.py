import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import trl_utils as u


def test_bootstrap_mean_ci_is_reproducible():
    values = [0, 1, 0, 0, 1, 0, 0, 0, 1, 0]
    first = u.bootstrap_mean_ci(values, n=500, seed=42)
    second = u.bootstrap_mean_ci(values, n=500, seed=42)
    assert first == second
    mean, lo, hi = first
    assert mean == 0.3
    assert lo <= mean <= hi


def test_bootstrap_mean_ci_constant_values():
    assert u.bootstrap_mean_ci([5, 5, 5], n=100) == (5.0, 5.0, 5.0)


def test_overconfident_table_counts_saved_answers():
    df = u.overconfident_table(["base_0.5b_rag", "v4_sft_0.5b"])
    assert df["answers"].tolist() == [200, 200]
    assert df["overconfident_answers"].tolist() == [1, 13]
    assert df["overconfident_pct"].tolist() == [0.5, 6.5]
    assert (df["overconfident_lo"] <= df["overconfident_pct"]).all()
    assert (df["overconfident_pct"] <= df["overconfident_hi"]).all()


def test_overconfident_matches_agree_with_flags():
    matches = u.overconfident_matches(["v4_sft_0.5b"])
    flagged = matches["question_id"].nunique()
    table = u.overconfident_table(["v4_sft_0.5b"])
    assert flagged == table["overconfident_answers"].iloc[0]
    counts = u.overconfident_term_counts(matches)
    assert counts.sum().sum() == len(matches)


def test_v1_v2_overconfident_table():
    df = u.v1_v2_overconfident_table()
    assert df["model"].tolist() == ["base", "v1_keyword", "v2_judge"]
    assert df["overconfident_answers"].tolist() == [4, 3, 6]
