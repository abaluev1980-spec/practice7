import numpy as np
from .base import Recommender


class Popular(Recommender):
    name = "popular"

    def score(self, users):
        return np.broadcast_to(self.popularity, (len(users), self.data.n_items))
