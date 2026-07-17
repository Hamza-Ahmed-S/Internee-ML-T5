import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def match_nearest_role(intern_vectors, role_vectors, role_names: list[str]) -> np.ndarray:
    """For each intern, find the industry role whose TF-IDF vector has the
    highest cosine similarity to the intern's TF-IDF vector.

    role_names must be in the same row order as role_vectors (see
    vectorize_interns_and_roles, which preserves industry_roles.keys() order).
    """
    similarities = cosine_similarity(intern_vectors, role_vectors)
    best_role_indices = similarities.argmax(axis=1)
    return np.array([role_names[i] for i in best_role_indices])
