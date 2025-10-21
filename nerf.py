import numpy as np

def align(p1, p2, mapping):
    """
    Aligns two sets of points using the Kabsch algorithm.
    """
    #Kabsch algorithm
    p1_mean = np.mean(p1[mapping[0]], axis=0)
    p2_mean = np.mean(p2[mapping[1]], axis=0)

    p1_centered = p1[mapping[0]] - p1_mean
    p2_centered = p2[mapping[1]] - p2_mean

    h = p1_centered.T @ p2_centered
    u, s, vh = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vh.T @ u.T))
    r = vh.T @ np.array([[1, 0, 0], [0, 1, 0], [0, 0, d]]) @ u.T

    return (p2-p2_mean) @ r + p1_mean
