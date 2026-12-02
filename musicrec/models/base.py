from __future__ import annotations

import numpy as np

from ..features import TrainingData


class Recommender:
    name = "base"

    def fit(self, data: TrainingData):
        self.data = data
        self.popularity = np.asarray(data.positive.sum(axis=0)).ravel()
        return self

    def score(self, users):
        raise NotImplementedError

    def recommend(self, users, k=10, batch_size=128):
        """-1 обозначает пустое место; неизвестный пользователь получает популярное.

        Равные оценки разрешаются исходным item_id (порядок словаря фиксируется в split).
        Исключаются ВСЕ просмотренные объекты, в том числе низко оценённые.
        """
        if k <= 0:
            raise ValueError("k должен быть положительным")
        users = np.atleast_1d(users).astype(int)
        result = np.full((len(users), k), -1, dtype=np.int64)
        for start in range(0, len(users), batch_size):
            subset = users[start:start + batch_size]
            known = (subset >= 0) & (subset < self.data.n_users)
            scores = np.tile(self.popularity.astype(np.float64), (len(subset), 1))
            if known.any():
                scores[known] = self.score(subset[known])
                empty = self.data.positive[subset[known]].getnnz(axis=1) == 0
                known_positions = np.flatnonzero(known)
                scores[known_positions[empty]] = self.popularity
                row, col = self.data.seen[subset[known]].nonzero()
                scores[known_positions[row], col] = -np.inf
            scores[~np.isfinite(scores)] = -np.inf
            width = min(k, self.data.n_items)
            order = np.argsort(-scores, axis=1, kind="stable")[:, :width]
            valid = np.isfinite(np.take_along_axis(scores, order, axis=1))
            result[start:start + len(subset), :width] = np.where(valid, order, -1)
        return result
