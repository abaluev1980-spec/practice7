"""Разбиение без использования тестовых рейтингов при обучении и фильтрации."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .sources import Catalogue


def k_core(frame: pd.DataFrame, minimum: int) -> pd.DataFrame:
    result = frame.copy()
    while len(result):
        eligible = ((result.groupby("user_id").user_id.transform("size") >= minimum)
                    & (result.groupby("item_id").item_id.transform("size") >= minimum))
        if eligible.all():
            break
        result = result.loc[eligible].copy()
    return result


@dataclass
class Partitions:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    user_ids: list[str]
    item_ids: list[str]
    audit: dict

    def final_train(self) -> pd.DataFrame:
        return pd.concat([self.train, self.validation], ignore_index=True).sort_values(
            ["timestamp", "user_id", "item_id"], kind="stable").reset_index(drop=True)


def make_partitions(catalogue: Catalogue, minimum: int, seed: int) -> Partitions:
    events = catalogue.events.sort_values(["timestamp", "user_id", "item_id"], kind="stable").reset_index(drop=True)
    audit = {"protocol": "global_temporal_80_10_10" if catalogue.explicit else "per_user_leave_one_out_validation_and_test",
             "raw_rows": catalogue.raw_rows, "duplicates_removed": catalogue.duplicate_rows,
             "unique_interactions": len(events), "raw_users": int(events.user_id.nunique()),
             "raw_items": int(events.item_id.nunique()), "minimum_train_interactions": minimum}
    if catalogue.explicit:
        first, second = [int(events.timestamp.quantile(q, interpolation="lower")) for q in (0.8, 0.9)]
        if first >= second:
            raise ValueError("Недостаточно разных временных меток для честного временного сплита")
        train = events.loc[events.timestamp <= first]
        validation = events.loc[(events.timestamp > first) & (events.timestamp <= second)]
        test = events.loc[events.timestamp > second]
        audit.update(train_end_utc=pd.to_datetime(first, unit="s", utc=True).isoformat(),
                     validation_end_utc=pd.to_datetime(second, unit="s", utc=True).isoformat())
    else:
        held_validation, held_test = [], []
        for user, history in events.groupby("user_id", sort=True):
            if len(history) < minimum + 2:
                continue
            independent_seed = int.from_bytes(hashlib.blake2b(f"{seed}:{user}".encode(), digest_size=8).digest(), "little")
            draw = np.random.default_rng(independent_seed).choice(history.index.to_numpy(), size=2, replace=False)
            held_validation.append(int(draw[0]))
            held_test.append(int(draw[1]))
        validation, test = events.loc[held_validation], events.loc[held_test]
        train = events.drop(index=held_validation + held_test)
    audit["split_rows_before_filter"] = {"train": len(train), "validation": len(validation), "test": len(test)}
    train = k_core(train, minimum)
    if train.empty:
        raise ValueError("После k-core нет обучающих данных. Проверьте датасет и порог.")
    user_ids, item_ids = sorted(train.user_id.unique()), sorted(train.item_id.unique())
    users, items = {v: i for i, v in enumerate(user_ids)}, {v: i for i, v in enumerate(item_ids)}

    def encode(frame, label):
        known_u, known_i = frame.user_id.isin(users), frame.item_id.isin(items)
        audit[label + "_excluded"] = {"unknown_user_rows": int((~known_u).sum()),
                                      "unknown_item_rows": int((~known_i).sum()),
                                      "total_rows": int((~(known_u & known_i)).sum())}
        result = frame.loc[known_u & known_i].copy()
        result["u"] = result.user_id.map(users).astype(int)
        result["i"] = result.item_id.map(items).astype(int)
        return result.sort_values(["timestamp", "u", "i"], kind="stable").reset_index(drop=True)

    train, validation, test = encode(train, "train"), encode(validation, "validation"), encode(test, "test")
    audit.update(train_users=len(users), train_items=len(items), train_rows=len(train),
                 validation_rows=len(validation), test_rows=len(test),
                 train_sparsity=1 - len(train) / (len(users) * len(items)),
                 dropped_training_rows=audit["split_rows_before_filter"]["train"] - len(train))
    pair_sets = [set(zip(frame.u, frame.i)) for frame in (train, validation, test)]
    if any(pair_sets[a] & pair_sets[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise AssertionError("Пересечение пар между train/validation/test")
    if catalogue.explicit and len(validation) and len(test):
        assert train.timestamp.max() < validation.timestamp.min()
        assert validation.timestamp.max() < test.timestamp.min()
    return Partitions(train, validation, test, user_ids, item_ids, audit)
