import numpy as np
import pandas as pd

SKILL_CATALOG = [
    "python", "sql", "excel", "statistics", "machine_learning",
    "data_visualization", "communication", "product_management", "git",
    "docker", "rest_apis", "figma", "ci_cd", "agile", "public_speaking",
    "postgresql", "pandas", "scikit_learn", "user_research", "wireframing",
    "kubernetes", "linux", "project_planning", "a_b_testing", "technical_writing",
]

INDUSTRY_ROLES = {
    "Data Analyst": ["python", "sql", "excel", "statistics", "data_visualization"],
    "Backend Developer": ["python", "sql", "postgresql", "rest_apis", "git", "docker"],
    "ML Engineer": ["python", "machine_learning", "pandas", "scikit_learn", "statistics", "git"],
    "Product Intern": ["product_management", "communication", "agile", "user_research", "a_b_testing"],
    "Designer": ["figma", "wireframing", "user_research", "communication", "public_speaking"],
    "DevOps Intern": ["docker", "kubernetes", "linux", "ci_cd", "git", "technical_writing"],
}


def generate_interns(n_interns: int = 150, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic interns, each with a hidden true_target_role and a
    noisy subset of that role's skills (most of the role's required skills,
    plus 0-2 unrelated extra skills), so there is real latent structure for
    clustering to recover while still containing genuine skill gaps.
    """
    rng = np.random.default_rng(seed)
    roles = list(INDUSTRY_ROLES.keys())
    other_skills_pool = SKILL_CATALOG

    rows = []
    for intern_id in range(1, n_interns + 1):
        true_role = rng.choice(roles)
        required = INDUSTRY_ROLES[true_role]

        n_have = rng.integers(max(1, len(required) - 2), len(required) + 1)
        n_have = min(n_have, len(required))
        held_skills = set(rng.choice(required, size=n_have, replace=False))

        n_extra = rng.integers(0, 3)
        candidates = [s for s in other_skills_pool if s not in required]
        extra_skills = set(rng.choice(candidates, size=n_extra, replace=False)) if n_extra > 0 else set()

        skills = sorted(held_skills | extra_skills)
        rows.append({"intern_id": intern_id, "true_target_role": true_role, "skills": skills})

    return pd.DataFrame(rows)
