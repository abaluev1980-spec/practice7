import copy
import numpy as np
import pandas as pd

from musicrec.features import prepare_training
from musicrec.sources import Catalogue, load_movielens
from musicrec.split import make_partitions, Partitions, k_core


def catalogue(explicit=True):
    rows = []
    for item in range(12):
        for user in range(6):
            rows.append((str(user), str(item), 5.0, item*10+user, "rock guitar" if item%2 else "jazz piano"))
    frame = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp", "review"])
    items = pd.DataFrame({"title": ["rock album" if i%2 else "jazz record" for i in range(12)],
                          "description": ["guitar music" if i%2 else "piano music" for i in range(12)],
                          "categories": ["rock" if i%2 else "jazz" for i in range(12)]}, index=[str(i) for i in range(12)])
    return Catalogue("amazon" if explicit else "lastfm", frame, items, explicit, raw_rows=len(frame))


def test_temporal_order_no_overlap_and_training_kcore():
    parts = make_partitions(catalogue(), 2, 73)
    assert parts.train.groupby("user_id").size().min() >= 2
    assert parts.train.groupby("item_id").size().min() >= 2
    pair = lambda frame: set(zip(frame.user_id, frame.item_id))
    assert not pair(parts.train) & pair(parts.validation)
    assert not pair(parts.train) & pair(parts.test)
    # Новые объекты не возвращаются в train по результатам будущего теста.
    assert parts.audit["test_excluded"]["unknown_item_rows"] > 0
    assert parts.train.timestamp.max() <= int(pd.Timestamp(parts.audit["train_end_utc"]).timestamp())


def test_leave_one_out_repeatability_and_exactly_one_holdout():
    first = make_partitions(catalogue(False), 2, 73)
    second = make_partitions(catalogue(False), 2, 73)
    pd.testing.assert_frame_equal(first.test, second.test)
    assert first.test.groupby("user_id").size().max() == 1
    assert first.validation.groupby("user_id").size().max() == 1


def test_kcore_repeats_until_both_thresholds_hold():
    frame = pd.DataFrame({"user_id": ["a", "a", "b", "b", "c"], "item_id": ["1", "2", "1", "2", "2"]})
    core = k_core(frame, 2)
    assert set(core.user_id) == {"a", "b"}
    assert len(core) == 4


def test_future_reviews_do_not_change_training_features():
    original = catalogue()
    parts = make_partitions(original, 2, 73)
    before = prepare_training(original, parts, parts.train, 4).text_vectors
    changed = copy.deepcopy(original)
    changed.events.loc[changed.events.timestamp > parts.train.timestamp.max(), "review"] = "LEAKEDTESTTOKEN "*100
    after = prepare_training(changed, parts, parts.train, 4).text_vectors
    np.testing.assert_array_equal(before.toarray(), after.toarray())


def test_heldout_user_tags_are_removed():
    original = catalogue(False)
    parts = make_partitions(original, 2, 73)
    original.tags = original.events[["user_id", "item_id"]].copy()
    original.tags["tag"] = np.where(original.tags.item_id.astype(int)%2, "rock", "jazz")
    before = prepare_training(original, parts, parts.train, 4)
    test_pairs = set(zip(parts.test.user_id, parts.test.item_id))
    mask = [pair in test_pairs for pair in zip(original.tags.user_id, original.tags.item_id)]
    original.tags.loc[mask, "tag"] = "futureleak"
    after = prepare_training(original, parts, parts.train, 4)
    np.testing.assert_array_equal(before.text_vectors.toarray(), after.text_vectors.toarray())
    assert before.audit["excluded_tag_rows"] > 0


def test_movielens_optional_loader_uses_common_schema(tmp_path):
    pd.DataFrame({"userId": [1, 2], "movieId": [11, 12], "rating": [4, 5], "timestamp": [100, 200]}).to_csv(tmp_path/"ratings.csv", index=False)
    pd.DataFrame({"movieId": [11, 12], "title": ["One", "Two"], "genres": ["Drama", "Comedy"]}).to_csv(tmp_path/"movies.csv", index=False)
    loaded = load_movielens(tmp_path)
    assert loaded.explicit
    assert {"user_id", "item_id", "rating", "timestamp", "review"} <= set(loaded.events)
    assert loaded.items.loc["11", "categories"] == "Drama"
