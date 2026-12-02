import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.preprocessing import normalize

from musicrec.features import TrainingData


@pytest.fixture
def training():
    rows = [(0, 0, 5), (0, 1, 4), (1, 1, 4), (1, 2, 5),
            (2, 0, 4), (2, 2, 5), (2, 3, 5), (3, 3, 4), (3, 4, 5)]
    events = pd.DataFrame(rows, columns=["u", "i", "rating"])
    matrix = sparse.csr_matrix((np.ones(len(rows)), (events.u, events.i)), shape=(4, 5), dtype=np.float32)
    vectors = normalize(sparse.csr_matrix([[1, 0, 1], [1, 0, 0], [1, 1, 0], [0, 1, 1], [0, 1, 0]], dtype=np.float32))
    return TrainingData(events, True, 4, 5, matrix, matrix.copy(), vectors,
                        pd.DataFrame({"title": list("ABCDE")}), [{"rock"}, {"rock"}, {"jazz"}, {"jazz"}, {"pop"}], {})
