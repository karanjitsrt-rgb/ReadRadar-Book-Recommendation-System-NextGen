"""Stage 03: build the book x user CSR matrix."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def build_matrix(ratings: pd.DataFrame) -> dict:
    """Build the CSR matrix directly, without a dense pivot (saves memory)."""
    if ratings.empty:
        raise ValueError("No ratings left after filtering. Lower the thresholds in config.yaml.")
    book_codes, isbns = pd.factorize(ratings["ISBN"], sort=True)
    user_codes, users = pd.factorize(ratings["User-ID"], sort=True)
    matrix = csr_matrix(
        (ratings["Book-Rating"].to_numpy(dtype=np.float32), (book_codes, user_codes)),
        shape=(len(isbns), len(users)),
    )
    return {"matrix": matrix, "isbns": list(isbns), "users": list(users)}


def memory_report(matrix: csr_matrix) -> dict:
    """Compare a float64 dense array with a float64 CSR matrix."""
    dense = matrix.shape[0] * matrix.shape[1] * 8
    compact = matrix.nnz * (8 + 4) + (matrix.shape[0] + 1) * 4
    return {"dense_kb": dense / 1024, "csr_kb": compact / 1024, "compression": dense / compact}
