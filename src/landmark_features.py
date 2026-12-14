"""Extra features computed from the 63 normalized landmark coordinates.

numpy only (no MediaPipe import), so training and the live app share it cheaply.
"""
import numpy as np

_IU = np.triu_indices(21, 1)


def featurize(X63):
    """(n, 63) normalized coordinates -> (n, 63 + 210): coordinates + all pairwise
    3D distances between the 21 landmarks.

    Distances describe finger/thumb relationships (e.g. thumb tip to finger bases,
    index tip to middle tip) directly, which helps with look-alike letters such as
    M/N/T/S, E/M and R/U.
    """
    X = np.atleast_2d(X63).astype(np.float32)
    pts = X.reshape(-1, 21, 3)
    d = np.linalg.norm(pts[:, :, None, :] - pts[:, None, :, :], axis=-1)
    return np.hstack([X, d[:, _IU[0], _IU[1]]])
