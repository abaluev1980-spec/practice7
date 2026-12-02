import numpy as np
from surprise import Dataset, Reader, SVD
from .base import Recommender


class ExplicitSVD(Recommender):
    name = "svd"

    def __init__(self, factors=50, epochs=25, seed=73):
        self.factors, self.epochs, self.seed = factors, epochs, seed

    def fit(self, data):
        if not data.explicit:
            raise ValueError("SVD требует явных оценок; числа прослушиваний рейтингами не являются")
        super().fit(data)
        trainset = Dataset.load_from_df(data.events[["u", "i", "rating"]], Reader(rating_scale=(1, 5))).build_full_trainset()
        self.estimator = SVD(n_factors=self.factors, n_epochs=self.epochs, random_state=self.seed).fit(trainset)
        user_order = np.array([trainset.to_inner_uid(u) for u in range(data.n_users)])
        item_order = np.array([trainset.to_inner_iid(i) for i in range(data.n_items)])
        self.user_vectors = self.estimator.pu[user_order]
        self.item_vectors = self.estimator.qi[item_order]
        self.user_bias, self.item_bias = self.estimator.bu[user_order], self.estimator.bi[item_order]
        self.mean = trainset.global_mean
        return self

    def score(self, users):
        return self.mean + self.user_bias[users, None] + self.item_bias[None, :] + self.user_vectors[users] @ self.item_vectors.T
