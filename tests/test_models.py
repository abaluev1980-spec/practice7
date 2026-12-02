import numpy as np
import pytest

from musicrec.models import create_model


@pytest.mark.parametrize("name", ["popular", "content", "svd", "bpr", "itemknn"])
def test_models_exclude_seen_and_repeat_the_same_output(name, training):
    first = create_model(name, factors=4, svd_epochs=3, bpr_iterations=5).fit(training)
    second = create_model(name, factors=4, svd_epochs=3, bpr_iterations=5).fit(training)
    actual = first.recommend(np.arange(4), 8)
    np.testing.assert_array_equal(actual, second.recommend(np.arange(4), 8))
    for user, row in enumerate(actual):
        valid = row[row >= 0]
        assert len(valid) == len(set(valid))
        assert not set(valid) & set(training.seen[user].indices)
        assert len(valid) == training.n_items - training.seen[user].nnz
    cold = first.recommend([-1], 3)
    popular = create_model("popular").fit(training).recommend([-1], 3)
    np.testing.assert_array_equal(cold, popular)


def test_vectorized_svd_matches_surprise_prediction(training):
    model = create_model("svd", factors=4, svd_epochs=3).fit(training)
    values = model.score(np.arange(4))
    for user in range(4):
        for item in range(5):
            assert values[user, item] == pytest.approx(model.estimator.predict(user, item, clip=False).est)


def test_bpr_adapter_matches_library_csr_recommend(training):
    model = create_model("bpr", factors=4, bpr_iterations=10).fit(training)
    item_ids, scores = model.estimator.recommend(0, training.positive[0].tocsr(), N=3)
    np.testing.assert_allclose(scores, model.score(np.array([0]))[0, item_ids], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(model.recommend([0], 3)[0], item_ids)


def test_svd_rejects_play_counts(training):
    training.explicit = False
    with pytest.raises(ValueError, match="явных оценок"):
        create_model("svd").fit(training)


def test_content_scores_are_cosines(training):
    scores = create_model("content").fit(training).score(np.arange(4))
    assert scores.min() >= 0
    assert scores.max() <= 1.00001
