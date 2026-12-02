from sklearn.preprocessing import normalize
from .base import Recommender


class Content(Recommender):
    name = "content"

    def fit(self, data):
        super().fit(data)
        # L2-нормировка профиля превращает скалярное произведение в косинус.
        self.profiles = normalize(data.positive @ data.text_vectors, norm="l2").tocsr()
        return self

    def score(self, users):
        return (self.profiles[users] @ self.data.text_vectors.T).toarray()
