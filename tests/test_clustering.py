import numpy as np
from skill_gap.data import INDUSTRY_ROLES, generate_interns
from skill_gap.vectorize import vectorize_interns_and_roles
from skill_gap.clustering import cluster_interns, cluster_purity


def test_cluster_interns_assigns_a_cluster_per_intern():
    interns = generate_interns(n_interns=150, seed=42)
    _, intern_vectors, _ = vectorize_interns_and_roles(interns, INDUSTRY_ROLES)

    labels = cluster_interns(intern_vectors, n_clusters=6, seed=42)

    assert len(labels) == len(interns)
    assert set(labels) <= set(range(6))


def test_cluster_interns_is_deterministic_given_seed():
    interns = generate_interns(n_interns=150, seed=42)
    _, intern_vectors, _ = vectorize_interns_and_roles(interns, INDUSTRY_ROLES)

    labels1 = cluster_interns(intern_vectors, n_clusters=6, seed=42)
    labels2 = cluster_interns(intern_vectors, n_clusters=6, seed=42)

    assert list(labels1) == list(labels2)


def test_cluster_purity_beats_random_chance():
    """With 6 roles and 6 clusters, random cluster assignment would match the
    true role only ~1/6 of the time on average; the fitted clusters should
    recover more real structure than that, given the generated skill overlap."""
    interns = generate_interns(n_interns=150, seed=42)
    _, intern_vectors, _ = vectorize_interns_and_roles(interns, INDUSTRY_ROLES)
    labels = cluster_interns(intern_vectors, n_clusters=6, seed=42)

    purity = cluster_purity(labels, interns["true_target_role"])
    assert purity > 1 / 6
