from skill_gap.data import SKILL_CATALOG, INDUSTRY_ROLES, generate_interns


def test_skill_catalog_has_at_least_20_skills():
    assert len(SKILL_CATALOG) >= 20
    assert len(SKILL_CATALOG) == len(set(SKILL_CATALOG))


def test_industry_roles_have_required_skills_from_catalog():
    assert len(INDUSTRY_ROLES) >= 6
    catalog_set = set(SKILL_CATALOG)
    for role, required_skills in INDUSTRY_ROLES.items():
        assert 5 <= len(required_skills) <= 8
        assert set(required_skills) <= catalog_set


def test_generate_interns_shape_and_columns():
    interns = generate_interns(n_interns=150, seed=42)
    assert len(interns) == 150
    assert set(interns.columns) == {"intern_id", "true_target_role", "skills"}
    assert set(interns["true_target_role"].unique()) <= set(INDUSTRY_ROLES.keys())


def test_generate_interns_skills_are_noisy_subset_of_role_requirements():
    interns = generate_interns(n_interns=150, seed=42)
    for _, intern in interns.iterrows():
        role_required = set(INDUSTRY_ROLES[intern["true_target_role"]])
        intern_skills = set(intern["skills"])
        overlap = intern_skills & role_required
        assert len(overlap) >= 1
        extra = intern_skills - role_required
        assert len(extra) <= 2


def test_generate_interns_is_deterministic_given_seed():
    i1 = generate_interns(n_interns=50, seed=7)
    i2 = generate_interns(n_interns=50, seed=7)
    assert i1.equals(i2)
