from skill_gap.data import INDUSTRY_ROLES, generate_interns
from skill_gap.vectorize import vectorize_interns_and_roles
from skill_gap.matching import match_nearest_role


def test_match_nearest_role_returns_valid_role_names():
    interns = generate_interns(n_interns=150, seed=42)
    _, intern_vectors, role_vectors = vectorize_interns_and_roles(interns, INDUSTRY_ROLES)

    matched_roles = match_nearest_role(intern_vectors, role_vectors, list(INDUSTRY_ROLES.keys()))

    assert len(matched_roles) == len(interns)
    assert set(matched_roles) <= set(INDUSTRY_ROLES.keys())


def test_match_nearest_role_recovers_true_role_better_than_chance():
    """Given interns are generated as noisy subsets of their true role's
    skills, nearest-role cosine matching should recover the true role for
    a solid majority of interns."""
    interns = generate_interns(n_interns=150, seed=42)
    _, intern_vectors, role_vectors = vectorize_interns_and_roles(interns, INDUSTRY_ROLES)

    matched_roles = match_nearest_role(intern_vectors, role_vectors, list(INDUSTRY_ROLES.keys()))
    accuracy = (matched_roles == interns["true_target_role"].values).mean()

    assert accuracy > 1 / 6
