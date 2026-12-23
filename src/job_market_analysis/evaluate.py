"""Evaluate skill extraction against the labeled held-out test set.

    uv run python -m job_market_analysis.evaluate sheet   # 1. write the labeling sheet
    uv run python -m job_market_analysis.evaluate check   # 3. write the human check sheet
    uv run python -m job_market_analysis.evaluate         # 2. score (+ 3. agreement, if filled)

Step 1 writes every non-junk test posting into a text file with an empty SKILLS: line.
The sheet shows no program output, so the labels are blind to what the extractor found.
The labels were filled in by an LLM from the posting text only. The sheet holds posting
text, so it is git-ignored; the labels are exported to data/labels/test_labels.csv
(ids and skill names only), which step 2 reads.

Step 3 checks the LLM labels: a person reviews a random sample of CHECK_N postings,
marking wrong labels and adding missing ones. The agreement says how far the reference
labels themselves can be trusted.

Step 2 compares labels with skills_all.csv, one (posting, skill) pair at a time:
    precision = correct pairs / pairs the program found
    recall    = correct pairs / pairs in the labels
Recall is given twice: against all labels (how much of the real skill demand we capture)
and against labels the dictionary knows (does the matching work, coverage aside).
"""

import re
import sys

import pandas as pd

from job_market_analysis.analysis import SKILLS_ALL_PATH, TABLES_DIR
from job_market_analysis.preprocess import POSTINGS_PATH
from job_market_analysis.skill_dictionary import DATA_DIR, SKILLS_PATH

LABELS_DIR = DATA_DIR / "labels"
SHEET_PATH = LABELS_DIR / "test_sheet.txt"
LABELS_PATH = LABELS_DIR / "test_labels.csv"
CHECK_SHEET_PATH = LABELS_DIR / "check_sheet.txt"
CHECK_PATH = LABELS_DIR / "check_labels.csv"
CHECK_N = 15

# Labeling rule: broad fields name a kind of job, not a skill. Dropped from the labels.
BROAD_FIELDS = {"ai", "backend", "frontend", "full-stack", "devops", "devsecops", "sre",
                "cloud", "security", "data science", "data engineering", "platform engineering"}
# Label spellings of a dictionary skill that the dictionary has no term for.
ALIASES = {"ai evaluation": "LLM evaluation"}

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
#   - broad fields that name a kind of job rather than a skill: backend, frontend,
#     full-stack, DevOps, cloud, security, data science, "AI" on its own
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


def export_labels() -> None:
    """SKILLS: lines of the filled sheet → test_labels.csv (id, label as written)."""
    text = SHEET_PATH.read_text(encoding="utf-8")
    ids = re.findall(r"^==== \d+/\d+ \| id (\d+) ====$", text, flags=re.M)
    lines = re.findall(r"^SKILLS:([^\n]*)$", text, flags=re.M)
    assert len(ids) == len(lines), "every posting needs exactly one SKILLS: line"
    rows = [(int(i), label.strip()) for i, line in zip(ids, lines)
            for label in line.split(",") if label.strip()]
    pd.DataFrame(rows, columns=["id", "label"]).to_csv(LABELS_PATH, index=False)


def gold_pairs() -> tuple[set, set]:
    """Labels as (id, skill) pairs, named like the dictionary; broad fields dropped.
    Also returns the dictionary's skill names."""
    dictionary = pd.read_csv(SKILLS_PATH)
    known = set(dictionary.canonical)
    to_canonical = ({t.lower(): c for t, c in zip(dictionary.term, dictionary.canonical)}
                    | {c.lower(): c for c in known} | {k: v for k, v in ALIASES.items()})
    labels = pd.read_csv(LABELS_PATH)
    labels = labels[~labels.label.str.lower().isin(BROAD_FIELDS)]
    skill = labels.label.map(lambda l: to_canonical.get(l.lower(), l))
    return set(zip(labels.id, skill)), known


def scores(found: set, gold: set) -> dict:
    correct = len(found & gold)
    p, r = correct / len(found), correct / len(gold)
    return {"Precision": p, "Recall": r, "F1": 2 * p * r / (p + r), "Labels": len(gold)}


def evaluate() -> None:
    if SHEET_PATH.exists():
        export_labels()
    gold, known = gold_pairs()
    postings = pd.read_json(POSTINGS_PATH, lines=True)
    test_ids = set(postings[(postings.split == "test") & ~postings.is_junk].id)
    found_df = pd.read_csv(SKILLS_ALL_PATH)
    found = set(zip(found_df.id, found_df.canonical)) & {(i, s) for i in test_ids for s in known}
    gold_known = {(i, s) for i, s in gold if s in known}

    table = pd.DataFrame({"All labels": scores(found, gold),
                          "Labels in the dictionary": scores(found, gold_known)}).T
    print(f"{len(test_ids)} test postings | {len(found)} pairs found | {len(gold)} labeled "
          f"({len(gold_known)} in the dictionary)\n")
    print(table.round(3).to_string())
    table["Labels"] = table["Labels"].astype(int)
    table.to_latex(TABLES_DIR / "evaluation.tex", float_format="%.2f", escape=True)

    def by_skill(pairs):
        return pd.Series([s for _, s in pairs]).value_counts().to_dict() if pairs else {}
    print("\nFalse positives (found, not labeled):", by_skill(found - gold))
    print("Missed, in the dictionary:", by_skill(gold_known - found))
    print("Missed, not in the dictionary:", by_skill(gold - gold_known - found))


CHECK_GUIDELINES = """\
# CHECK SHEET: are the LLM labels right?
#
# For each posting, LABELS: shows what the LLM labeled (broad fields already removed).
# Read the posting, then fill in two lines, comma-separated:
#     WRONG:   labels from LABELS: that are not skills of this job
#     MISSING: skills of this job that LABELS: forgot
# Leave a line empty if there is nothing to add. Don't edit the LABELS: line.
# Same rules as the labeling sheet: skills the job asks for or the team works with;
# not the company's product or market, company names, soft skills or broad fields
# (backend, frontend, full-stack, DevOps, cloud, security, data science, "AI" alone).
"""


def labels_by_id() -> dict[int, list[str]]:
    """LLM labels per test posting, as written, broad fields removed."""
    labels = pd.read_csv(LABELS_PATH)
    labels = labels[~labels.label.str.lower().isin(BROAD_FIELDS)]
    return labels.groupby("id").label.apply(list).to_dict()


def make_check_sheet() -> None:
    """Write CHECK_N random test postings with their LLM labels. Refuses to overwrite."""
    if CHECK_SHEET_PATH.exists():
        sys.exit(f"{CHECK_SHEET_PATH} already exists: delete it by hand to start over.")
    postings = pd.read_json(POSTINGS_PATH, lines=True)
    test = postings[(postings.split == "test") & ~postings.is_junk]
    sample = test.sample(CHECK_N, random_state=2026).sort_values("id")
    labels = labels_by_id()
    blocks = [f"==== {i}/{CHECK_N} | id {row.id} ====\n{row.clean}\n\n"
              f"LABELS: {', '.join(labels.get(row.id, []))}\nWRONG: \nMISSING: \n"
              for i, row in enumerate(sample.itertuples(), 1)]
    CHECK_SHEET_PATH.write_text(CHECK_GUIDELINES + "\n" + "\n".join(blocks), encoding="utf-8")
    print(f"{CHECK_N} postings written to {CHECK_SHEET_PATH}")


def export_check() -> None:
    """WRONG:/MISSING: lines of the check sheet → check_labels.csv, one row per posting."""
    text = CHECK_SHEET_PATH.read_text(encoding="utf-8")
    ids = re.findall(r"^==== \d+/\d+ \| id (\d+) ====$", text, flags=re.M)
    wrong = re.findall(r"^WRONG:([^\n]*)$", text, flags=re.M)
    missing = re.findall(r"^MISSING:([^\n]*)$", text, flags=re.M)
    assert len(ids) == len(wrong) == len(missing), "every posting needs WRONG: and MISSING:"
    clean = lambda line: "; ".join(l.strip() for l in line.split(",") if l.strip())
    pd.DataFrame({"id": [int(i) for i in ids], "wrong": map(clean, wrong),
                  "missing": map(clean, missing)}).to_csv(CHECK_PATH, index=False)


def agreement() -> None:
    """How many LLM labels the person kept, and how many skills the LLM missed."""
    check = pd.read_csv(CHECK_PATH, keep_default_na=False)
    labels = labels_by_id()
    shown = sum(len(labels.get(i, [])) for i in check.id)
    count = lambda col: sum(len([x for x in v.split(";") if x.strip()]) for v in check[col])
    wrong, missing = count("wrong"), count("missing")
    kept = shown - wrong
    print(f"\nHuman check of {len(check)} postings: {shown} LLM labels, {wrong} wrong, "
          f"{missing} missing")
    print(f"  LLM labels confirmed: {kept / shown:.0%} | skills the LLM found: "
          f"{kept / (kept + missing):.0%}")


if __name__ == "__main__":
    if sys.argv[1:] == ["sheet"]:
        make_sheet()
    elif sys.argv[1:] == ["check"]:
        make_check_sheet()
    elif not sys.argv[1:]:
        evaluate()
        if CHECK_SHEET_PATH.exists():
            export_check()
        if CHECK_PATH.exists():
            agreement()
    else:
        sys.exit("usage: python -m job_market_analysis.evaluate [sheet | check]")
