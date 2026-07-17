SKILL_TRAINING_MAP = {
    "python": "Python Fundamentals Course",
    "sql": "SQL Querying Workshop",
    "excel": "Advanced Excel for Analysts",
    "statistics": "Applied Statistics Bootcamp",
    "machine_learning": "Intro to Machine Learning",
    "data_visualization": "Data Visualization with Python",
    "communication": "Professional Communication Skills",
    "product_management": "Product Management Fundamentals",
    "git": "Git & Version Control Basics",
    "docker": "Docker for Developers",
    "rest_apis": "Designing REST APIs",
    "figma": "UI Design with Figma",
    "ci_cd": "CI/CD Pipelines Workshop",
    "agile": "Agile & Scrum Fundamentals",
    "public_speaking": "Public Speaking for Professionals",
    "postgresql": "PostgreSQL for Developers",
    "pandas": "Data Analysis with Pandas",
    "scikit_learn": "Machine Learning with scikit-learn",
    "user_research": "User Research Methods",
    "wireframing": "Wireframing & Prototyping",
    "kubernetes": "Kubernetes Fundamentals",
    "linux": "Linux System Administration Basics",
    "project_planning": "Project Planning Essentials",
    "a_b_testing": "A/B Testing for Product Teams",
    "technical_writing": "Technical Writing Workshop",
}


def compute_gaps(intern_skills: list[str], matched_role: str, industry_roles: dict[str, list[str]]) -> list[str]:
    """Return the list of skills required by matched_role that intern_skills
    does not contain (plain set difference, since skills are binary
    has/doesn't-have)."""
    required = set(industry_roles[matched_role])
    held = set(intern_skills)
    return sorted(required - held)


def suggest_trainings(gap_skills: list[str]) -> dict[str, str]:
    """Map each gap skill to its suggested training topic via SKILL_TRAINING_MAP."""
    return {skill: SKILL_TRAINING_MAP[skill] for skill in gap_skills}
