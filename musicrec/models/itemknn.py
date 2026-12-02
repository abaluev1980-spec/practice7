import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from .base import Recommender


class ItemKNN(Recommender):
    """Косинус между аудиториями объектов + shrinkage при малом пересечении."""
    name = "itemknn"

    def __init__(self, neighbors=50, shrinkage=10.0):
        self.neighbors, self.shrinkage = neighbors, shrinkage

    def fit(self, data):
        super().fit(data)
        audiences = normalize(data.positive.T, norm="l2").tocsr()
        similarities = (audiences @ audiences.T).tocsr()
        overlaps = (data.positive.T @ data.positive).tocsr()
        # Одинаковая структура не гарантируется sparse-умножением: используем multiply.
        overlaps.data /= overlaps.data + self.shrinkage
        similarities = similarities.multiply(overlaps).tocsr()
        similarities.setdiag(0)
        similarities.eliminate_zeros()
        rows, columns, weights = [], [], []
        for item in range(data.n_items):
            start, end = similarities.indptr[item:item + 2]
            ids, values = similarities.indices[start:end], similarities.data[start:end]
            selected = np.lexsort((ids, -values))[:self.neighbors]
            rows.extend([item] * len(selected))
            columns.extend(ids[selected])
            weights.extend(values[selected])
        self.similarities = sparse.csr_matrix((weights, (rows, columns)), shape=(data.n_items, data.n_items))
        return self

    def score(self, users):
        return (self.data.positive[users] @ self.similarities).toarray()
