import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def cluster_interns(intern_vectors, n_clusters: int = 6, seed: int = 42) -> np.ndarray:
    """Cluster interns by their TF-IDF skill vectors using K-Means.
    Returns an array of cluster labels, one per intern."""
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    return kmeans.fit_predict(intern_vectors)


def cluster_purity(labels: np.ndarray, true_roles: pd.Series) -> float:
    """Fraction of interns whose cluster's majority true_target_role matches
    their own true_target_role. A simple, well-known clustering evaluation
    metric for when ground-truth labels are available (as they are here,
    since we control data generation)."""
    df = pd.DataFrame({"cluster": labels, "true_role": true_roles.values})
    majority_role_per_cluster = df.groupby("cluster")["true_role"].agg(
        lambda roles: roles.value_counts().idxmax()
    )
    predicted_role = df["cluster"].map(majority_role_per_cluster)
    return float((predicted_role.values == df["true_role"].values).mean())
