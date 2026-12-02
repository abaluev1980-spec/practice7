import numpy as np
import pytest

from musicrec.metrics import ranking_metrics, bootstrap_interval, catalogue_metrics, tail_quota_rerank


def test_hand_calculated_example():
    result = ranking_metrics([10, 99, 20], {10, 20}, 3)
    assert result["precision"] == pytest.approx(2/3)
    assert result["recall"] == 1
    assert result["map"] == pytest.approx((1+2/3)/2)
    assert result["ndcg"] == pytest.approx(1.5/(1+1/np.log2(3)))


def test_ideal_dcg_includes_relevant_items_beyond_returned_list():
    values = ranking_metrics([1, 8, 9], {1, 2, 3, 4}, 3)
    assert values["map"] == pytest.approx(1/3)
    assert values["recall"] == 0.25
    assert values["ndcg"] == pytest.approx(1/(1+1/np.log2(3)+0.5))


def test_short_lists_duplicate_ids_empty_relevance():
    assert ranking_metrics([1], {1}, 5)["precision"] == 0.2
    assert ranking_metrics([1, 1, -1], {1}, 3)["recall"] == 1
    assert all(value == 0 for value in ranking_metrics([2, 3], set(), 2).values())
    with pytest.raises(ValueError):
        ranking_metrics([], set(), 0)


def test_bootstrap_is_paired_deterministic_and_signed():
    differences = np.array([0.1, 0.2, 0.3])
    assert bootstrap_interval(differences, samples=100) == bootstrap_interval(differences, samples=100)
    lower, upper = bootstrap_interval(differences, samples=100)
    assert 0 < lower <= upper
    assert bootstrap_interval(np.zeros(4), samples=100) == (0, 0)


def test_coverage_counts_unique_ids_and_ignores_padding(training):
    result = catalogue_metrics(np.array([[0, 1], [1, -1]]), training, 2)
    assert result["coverage"] == pytest.approx(2/5)
    assert result["recommended_unique"] == 2


def test_tail_quota_changes_only_needed_positions():
    pool = np.array([[0, 1, 2, 3, 4, 5]])
    mask = np.array([False, False, False, True, True, True])
    assert tail_quota_rerank(pool, mask, 4, 0).tolist() == [[0, 1, 2, 3]]
    assert tail_quota_rerank(pool, mask, 4, 0.5).tolist() == [[0, 1, 3, 4]]
    assert len(set(tail_quota_rerank(pool, mask, 4, 1)[0])) == 4
