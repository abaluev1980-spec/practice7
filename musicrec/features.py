"""Признаки получают только разрешённую на данном этапе историю."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .sources import Catalogue
from .split import Partitions


@dataclass
class TrainingData:
    events: pd.DataFrame
    explicit: bool
    n_users: int
    n_items: int
    seen: sparse.csr_matrix
    positive: sparse.csr_matrix
    text_vectors: sparse.csr_matrix
    items: pd.DataFrame
    categories: list[set[str]]
    audit: dict


def prepare_training(catalogue: Catalogue, partitions: Partitions, events: pd.DataFrame, threshold: float) -> TrainingData:
    items = catalogue.items.reindex(partitions.item_ids).fillna("").copy()
    n_users, n_items = len(partitions.user_ids), len(partitions.item_ids)
    shape = n_users, n_items
    seen = sparse.csr_matrix((np.ones(len(events), dtype=np.float32), (events.u, events.i)), shape=shape)
    positives = events.loc[events.rating >= threshold] if catalogue.explicit else events
    positive = sparse.csr_matrix((np.ones(len(positives), dtype=np.float32), (positives.u, positives.i)), shape=shape)
    assert seen.format == positive.format == "csr"
    audit = {"positive_rows": len(positives), "users_without_positive_train": int((positive.getnnz(axis=1) == 0).sum()),
             "items_without_title": int(items.title.eq("").sum()),
             "items_without_description": int(items.description.eq("").sum())}
    if catalogue.name == "lastfm":
        # Тег автора для отложенной пары пользователь-исполнитель не является доступной информацией.
        tags = catalogue.tags.merge(events[["user_id", "item_id"]], on=["user_id", "item_id"], how="inner", validate="many_to_one")
        tags = tags.loc[tags.tag.str.len() > 0].copy()
        counts = tags.groupby(["item_id", "tag"], sort=True).size().rename("count").reset_index()
        counts = counts.sort_values(["item_id", "count", "tag"], ascending=[True, False, True], kind="stable")
        texts, categories = {}, {}
        for item, group in counts.groupby("item_id", sort=True):
            texts[item] = " ".join(" ".join([str(row.tag)] * min(int(row.count), 3)) for row in group.head(40).itertuples())
            categories[item] = "|".join(group.tag.head(3))
        items["document"] = pd.Series(texts).reindex(items.index).fillna("")
        items["categories"] = pd.Series(categories).reindex(items.index).fillna("")
        audit.update(allowed_tag_rows=len(tags), excluded_tag_rows=len(catalogue.tags) - len(tags))
    else:
        ordered = events.sort_values(["timestamp", "u", "i"], kind="stable")
        reviews = ordered.groupby("item_id", sort=True).review.apply(lambda values: " ".join(str(v)[:600] for v in values.head(5)))
        items["document"] = (items.title + " " + items.description.str.slice(0, 2000)
                              + " " + items.categories.str.replace("|", " ", regex=False)
                              + " " + reviews.reindex(items.index).fillna(""))
        audit["review_source_rows"] = len(events)
    vectorizer = TfidfVectorizer(min_df=2, max_df=0.98, max_features=12000, stop_words="english",
                                sublinear_tf=True, norm="l2", dtype=np.float32,
                                token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]{1,}\b")
    vectors = vectorizer.fit_transform(items.document).tocsr()
    audit.update(vocabulary_size=len(vectorizer.vocabulary_),
                 items_without_text_vector=int((vectors.getnnz(axis=1) == 0).sum()))
    categories = [set(str(value).split("|")) - {"", "(no genres listed)"} for value in items.categories]
    items = items.reset_index().rename(columns={"index": "item_id"})
    return TrainingData(events, catalogue.explicit, n_users, n_items, seen, positive, vectors, items, categories, audit)
