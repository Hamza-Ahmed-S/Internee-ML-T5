import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def skills_to_text(skills: list[str]) -> str:
    """Join a list of skill identifiers into a space-separated text blob
    suitable for TF-IDF vectorization."""
    return " ".join(skills)


def fit_vectorizer(corpus: list[str]) -> TfidfVectorizer:
    """Fit a TF-IDF vectorizer over the given corpus of skill-blob strings."""
    vectorizer = TfidfVectorizer()
    vectorizer.fit(corpus)
    return vectorizer


def vectorize_interns_and_roles(interns: pd.DataFrame, industry_roles: dict[str, list[str]]):
    """Fit one shared TF-IDF vectorizer across all intern and role skill-blobs,
    then transform each into the same feature space so intern and role
    vectors are directly comparable.

    Returns (vectorizer, intern_vectors, role_vectors) where intern_vectors
    and role_vectors are sparse matrices with matching column dimension.
    role_vectors row order matches industry_roles.keys() iteration order.
    """
    intern_texts = [skills_to_text(skills) for skills in interns["skills"]]
    role_texts = [skills_to_text(skills) for skills in industry_roles.values()]

    vectorizer = fit_vectorizer(intern_texts + role_texts)
    intern_vectors = vectorizer.transform(intern_texts)
    role_vectors = vectorizer.transform(role_texts)

    return vectorizer, intern_vectors, role_vectors
