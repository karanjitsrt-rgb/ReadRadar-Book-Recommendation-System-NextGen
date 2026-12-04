"""Stage 04: fit the cosine KNN index."""
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def train_model(matrix: csr_matrix, n_neighbors: int) -> NearestNeighbors:
    # Cosine distance already normalises by vector length.
    model = NearestNeighbors(metric="cosine", algorithm="brute",
                             n_neighbors=min(n_neighbors, matrix.shape[0]))
    return model.fit(matrix)
