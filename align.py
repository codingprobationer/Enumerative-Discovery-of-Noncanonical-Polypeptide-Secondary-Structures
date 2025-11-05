# align.py
import numpy as np

def align(positions_A, positions_B, mapping):
    """
    Aligns molecule B to molecule A using the Kabsch algorithm.

    :param positions_A: Array of atomic coordinates for the reference molecule (A).
    :param positions_B: Array of atomic coordinates for the molecule to be aligned (B).
    :param mapping: A tuple containing two tuples of corresponding atom indices: (indices_A, indices_B).
    :return: The full atomic coordinate array of B, aligned to A.
    """

    indices_A, indices_B = mapping

    # Select the subset of atoms for alignment based on the mapping
    sub_A = positions_A[list(indices_A)]
    sub_B = positions_B[list(indices_B)]

    # Calculate the centroid of each subset
    centroid_A = np.mean(sub_A, axis=0)
    centroid_B = np.mean(sub_B, axis=0)

    # Translate the subsets to the origin
    sub_A_centered = sub_A - centroid_A
    sub_B_centered = sub_B - centroid_B

    # Calculate the covariance matrix
    H = sub_B_centered.T @ sub_A_centered

    # Perform Singular Value Decomposition (SVD)
    U, S, Vt = np.linalg.svd(H)

    # Calculate the rotation matrix
    R = Vt.T @ U.T

    # Correct for reflection if necessary
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Calculate the translation vector
    t = centroid_A - R @ centroid_B

    # Apply the rotation and translation to the entire molecule B
    positions_B_aligned = (R @ positions_B.T).T + t

    return positions_B_aligned
