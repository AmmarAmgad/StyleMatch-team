"""Match two garment crops point by point: SIFT, Lowe's ratio test, RANSAC."""
import cv2
import numpy as np

MIN_MATCHES = 4            # two points always define a transformation, so fewer matches prove nothing
SCALE_RANGE = (0.25, 4.0)  # a stronger enlargement or reduction is not plausible


def nearest_two(descriptors_a, descriptors_b):
    """For each descriptor of A: its nearest one in B, and distance to nearest / to second nearest.

    Same result as cv2.BFMatcher (tested), but several times faster, because all distances
    come from one matrix product: |a - b|^2 = |a|^2 + |b|^2 - 2 a.b
    """
    if len(descriptors_a) == 0 or len(descriptors_b) < 2:
        return np.zeros(0, int), np.zeros(0)
    a, b = descriptors_a.astype(np.float32), descriptors_b.astype(np.float32)
    squared = (a ** 2).sum(axis=1)[:, None] + (b ** 2).sum(axis=1) - 2 * a @ b.T
    rows = np.arange(len(a))
    nearest = squared.argmin(axis=1)
    first = squared[rows, nearest]
    squared[rows, nearest] = np.inf  # hide the nearest one to find the second
    second = squared.min(axis=1)
    return nearest, np.sqrt(first / np.maximum(second, 1e-6))


def find_transformation(points_a, points_b, threshold):
    """RANSAC: the rotation + uniform scaling + translation from A to B that most pairs agree with.

    Returns the 2x3 matrix (None if there is no plausible one) and which pairs agree with it.
    """
    nothing = None, np.zeros(len(points_a), bool)
    if len(points_a) < MIN_MATCHES:
        return nothing
    matrix, agree = cv2.estimateAffinePartial2D(points_a, points_b, method=cv2.RANSAC, ransacReprojThreshold=threshold)
    if matrix is None:
        return nothing
    scale = np.hypot(matrix[0, 0], matrix[1, 0])
    agree = agree.ravel().astype(bool)
    if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1] or agree.sum() < MIN_MATCHES:
        return nothing
    return matrix, agree


def match_crops(points_a, descriptors_a, points_b, descriptors_b, ratio, threshold):
    """All steps. Points are (x, y, size, angle) in crop pixels.

    Returns the matches after the ratio test (index in A, index in B), which of them
    are inliers, their number, and the transformation (None if nothing plausible was found).
    """
    nearest, values = nearest_two(descriptors_a, descriptors_b)
    a = np.flatnonzero(values < ratio)
    b = nearest[a]
    matrix, agree = find_transformation(points_a[a, :2], points_b[b, :2], threshold)
    return {"matches": np.stack([a, b], axis=1), "agree": agree, "inliers": int(agree.sum()), "matrix": matrix}
