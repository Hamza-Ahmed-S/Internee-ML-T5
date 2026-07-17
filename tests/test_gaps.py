import pandas as pd
from skill_gap.data import INDUSTRY_ROLES
from skill_gap.gaps import compute_gaps, suggest_trainings, SKILL_TRAINING_MAP


def test_skill_training_map_covers_all_skills_in_all_roles():
    all_required_skills = {skill for skills in INDUSTRY_ROLES.values() for skill in skills}
    assert all_required_skills <= set(SKILL_TRAINING_MAP.keys())


def test_compute_gaps_returns_missing_skills():
    intern_skills = ["python", "excel"]
    matched_role = "Data Analyst"
    gaps = compute_gaps(intern_skills, matched_role, INDUSTRY_ROLES)
    assert set(gaps) == set(INDUSTRY_ROLES["Data Analyst"]) - set(intern_skills)


def test_compute_gaps_empty_when_intern_has_all_required_skills():
    matched_role = "Designer"
    intern_skills = list(INDUSTRY_ROLES["Designer"]) + ["python"]
    gaps = compute_gaps(intern_skills, matched_role, INDUSTRY_ROLES)
    assert gaps == []


def test_suggest_trainings_maps_each_gap_to_a_suggestion():
    gaps = ["python", "sql"]
    suggestions = suggest_trainings(gaps)
    assert len(suggestions) == 2
    assert suggestions["python"] == SKILL_TRAINING_MAP["python"]
    assert suggestions["sql"] == SKILL_TRAINING_MAP["sql"]


def test_suggest_trainings_empty_gaps_returns_empty_dict():
    assert suggest_trainings([]) == {}
