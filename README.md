# Skill Gap Analysis Tool

Analyzes intern skills against industry role requirements using TF-IDF + K-Means clustering, identifies missing skills per intern via nearest-role matching, and suggests training for each gap.

Built for the Internee.pk virtual internship task: *Skill Gap Analysis Tool*.

## Overview

- Generates a synthetic skill catalog (25 skills), 6 industry roles (each with 5-8 required skills), and 150 synthetic interns (no real intern skills database or job descriptions were provided for this task)
- Vectorizes intern and role skill sets with a shared **TF-IDF** representation
- Clusters interns by skill-profile similarity with **K-Means** (k=6)
- Matches each intern to their nearest industry role via cosine similarity
- Computes skill gaps (matched role's required skills minus the intern's actual skills) and maps each gap to a suggested training topic

## Project structure

```
skill_gap/
  data.py         # skill catalog, industry roles, synthetic intern generation
  vectorize.py    # shared TF-IDF vectorization of interns + roles
  clustering.py   # K-Means clustering + cluster-purity evaluation
  matching.py     # nearest-role matching via cosine similarity
  gaps.py         # gap computation + training suggestion lookup
tests/            # pytest unit tests for the above
skill_gap_analysis.ipynb   # main notebook: EDA, clustering, matching, gap analysis
requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

Open and run the notebook:

```bash
jupyter notebook skill_gap_analysis.ipynb
```

Or run the test suite:

```bash
pytest -v
```

## Results

On the synthetic dataset, K-Means clustering achieves ~97% purity against each intern's hidden "true target role" (used only for validation, not fed into the model), and nearest-role cosine matching achieves ~97% accuracy against the same hidden label — confirming the pipeline recovers genuine skill-profile structure rather than clustering noise. Each intern's matched role, missing skills, and suggested trainings are available via `analyze_intern_by_id(intern_id)`.

## Notes

Since no real data was supplied, the dataset is synthetically generated: each intern has a hidden "true target role" (used only for generation and validation) and a noisy subset of that role's required skills, so genuine skill gaps exist to detect. Skills are binary (has/doesn't-have) — no proficiency levels. Training suggestions come from a static skill-to-training lookup table (`SKILL_TRAINING_MAP` in `skill_gap/gaps.py`), not a separate ML model or reuse of T3's course recommender, to keep this task's scope self-contained.
