import pandas as pd
from skill_gap.data import INDUSTRY_ROLES, generate_interns
from skill_gap.vectorize import skills_to_text, fit_vectorizer, vectorize_interns_and_roles


def test_skills_to_text_joins_with_spaces():
    assert skills_to_text(["python", "sql", "excel"]) == "python sql excel"


def test_vectorize_interns_and_roles_shapes():
    interns = generate_interns(n_interns=30, seed=1)
    vectorizer, intern_vectors, role_vectors = vectorize_interns_and_roles(interns, INDUSTRY_ROLES)

    assert intern_vectors.shape[0] == len(interns)
    assert role_vectors.shape[0] == len(INDUSTRY_ROLES)
    assert intern_vectors.shape[1] == role_vectors.shape[1]


def test_vectorize_interns_and_roles_shares_vocabulary():
    interns = generate_interns(n_interns=30, seed=1)
    vectorizer, intern_vectors, role_vectors = vectorize_interns_and_roles(interns, INDUSTRY_ROLES)
    assert "python" in vectorizer.vocabulary_
