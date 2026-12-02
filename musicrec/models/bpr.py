import numpy as np
from implicit.cpu.bpr import BayesianPersonalizedRanking
from .base import Recommender


class ImplicitBPR(Recommender):
    name = "bpr"

    def __init__(self, factors=50, iterations=100, seed=73):
        self.factors, self.iterations, self.seed = factors, iterations, seed

    def fit(self, data):
        super().fit(data)
        matrix = data.positive.astype(np.float32).tocsr()
        if matrix.format != "csr" or matrix.shape != (data.n_users, data.n_items):
            raise ValueError("implicit требует CSR users × items")
        self.estimator = BayesianPersonalizedRanking(
            factors=self.factors, learning_rate=0.05, regularization=0.01,
            iterations=self.iterations, random_state=self.seed, num_threads=1,
            verify_negative_samples=True)
        self.estimator.fit(matrix, show_progress=False)
        return self

    def score(self, users):
        # Векторизованное ранжирование по обученным библиотекой факторам;
        # общие кандидаты и разрешение ничьих задаёт базовый recommend.
        return self.estimator.user_factors[users] @ self.estimator.item_factors.T
