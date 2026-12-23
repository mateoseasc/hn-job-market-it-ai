"""Evaluate skill extraction against the hand-labeled held-out test set.

    uv run python -m job_market_analysis.evaluate sheet   # 1. write the labeling sheet

Step 1 writes every non-junk test posting into a text file with an empty SKILLS: line.
The sheet shows no program output, so the labels are blind to what the extractor found.
It holds posting text, so it is git-ignored; the labels themselves will be exported to
data/labels/test_labels.csv (ids and skill names only).
"""

import sys

import pandas as pd

from job_market_analysis.preprocess import POSTINGS_PATH
from job_market_analysis.skill_dictionary import DATA_DIR

LABELS_DIR = DATA_DIR / "labels"
SHEET_PATH = LABELS_DIR / "test_sheet.txt"

GUIDELINES = """\
# LABELING SHEET: held-out test set
#
# For each posting, list its skills on the SKILLS: line, comma-separated:
#     SKILLS: Python, AWS, React, Distributed systems
#
# What counts as a skill: a technology or technical area the job asks for or the team
# works with: languages, frameworks, databases, cloud/devops tools, AI/ML/data concepts
# (LLMs, RAG, machine learning), technical areas (distributed systems, embedded systems).
#
# What does not count:
#   - the company's product or market ("we build AI for lawyers" is not a skill,
#     "you will build LLM agents" is)
#   - company names ("ex-Google", "backed by OpenAI")
#   - soft skills, degrees, years of experience, languages like English or Spanish
#
# Write names as they come to you (Postgres, k8s, GCP...); the script maps known
# variants to one name. Each skill once per posting. No skills: leave SKILLS: empty.
# Label from the text only: don't look at what the program found.
"""


def make_sheet() -> None:
    """Write the labeling sheet. Refuses to overwrite: the filled sheet is hand work."""
    if SHEET_PATH.exists():
        sys.exit(f"{SHEET_PATH} already exists: delete it by hand to start over.")
    postings = pd.read_json(POSTINGS_PATH, lines=True)
    test = postings[(postings.split == "test") & ~postings.is_junk].sort_values("id")
    blocks = [f"==== {i}/{len(test)} | id {row.id} ====\n{row.clean}\n\nSKILLS: \n"
              for i, row in enumerate(test.itertuples(), 1)]
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    SHEET_PATH.write_text(GUIDELINES + "\n" + "\n".join(blocks), encoding="utf-8")
    print(f"{len(test)} postings written to {SHEET_PATH}")


if __name__ == "__main__":
    if sys.argv[1:] == ["sheet"]:
        make_sheet()
    else:
        sys.exit("usage: python -m job_market_analysis.evaluate sheet")
