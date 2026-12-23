"""Build the skill dictionary: Stack Overflow 2026 technologies ∩ development postings + curation.

    uv run python -m job_market_analysis.skill_dictionary

1. Candidates: every technology in the Stack Overflow Developer Survey 2026, split into match
   variants ("Docker / Docker Compose" → Docker, Docker Compose), counted in the DEVELOPMENT
   postings → data/dictionary/so_candidates.csv
2. Dictionary: candidates found in ≥1 dev posting, minus the drops, with the overrides and the
   manual supplement from curation.py → data/dictionary/skills.csv (+ dropped.csv, for the report)

Only the dev split is used: the test postings must not influence the dictionary. The dev split
is fixed, so the build is deterministic; new data is handled by applying this dictionary to it.

Data source: https://github.com/StackExchange/Survey/tree/main/packages/archive/2026
(survey_results_public.csv, saved to data/external/so_survey_2026/).
Stack Overflow Developer Survey 2026, Stack Exchange Inc., licensed under the Open Database
License (ODbL) 1.0; the derived candidate list and dictionary are too.
"""

import re

import pandas as pd

from job_market_analysis import curation
from job_market_analysis.preprocess import load_clean
from job_market_analysis.split import SPLIT_PATH

DATA_DIR = SPLIT_PATH.parents[1]
SO_CSV = DATA_DIR / "external" / "so_survey_2026" / "survey_results_public.csv"
DICT_DIR = DATA_DIR / "dictionary"
CANDIDATES_PATH = DICT_DIR / "so_candidates.csv"
SKILLS_PATH = DICT_DIR / "skills.csv"
DROPPED_PATH = DICT_DIR / "dropped.csv"

# Survey question → our category. When a technology appears in several questions
# (e.g. Sentry, Datadog), the first category in this order wins.
# Left out on purpose: CommPlat (YouTube, Reddit...) and KnowMgmt (Confluence, Notion...),
# which are platforms people use, not skills employers ask for.
SO_COLUMNS = {
    "LanguagesHaveWorkedWith": "language",
    "DatabasesHaveWorkedWith": "database",
    "WebFrameworkHaveWorkedWith": "web_framework",
    "CloudPlatHaveWorkedWith": "cloud_devops",
    "CodeTestHaveWorkedWith": "testing_monitoring",
    "SecOpsHaveWorkedWith": "security",
    "EntSearchHaveWorkedWith": "search",
    "LLMHaveWorkedWith": "ai_provider",
    "AIOrchHaveWorkedWith": "ai_framework",
    "AIMemHaveWorkedWith": "ai_framework",
    "AIObsHaveWorkedWith": "ai_ops",
    "AICodeAgentHaveWorkedWith": "ai_coding_tool",
    "AINoCodeHaveWorkedWith": "ai_coding_tool",
    "AIAutomateHaveWorkedWith": "automation",
    "DevIDEHaveWorkedWith": "dev_tool",
}

# A skill name can't be glued to letters, digits or "#", or be followed by "++":
# "C" must not match inside "C++", "C#" or "CSS"; "Go" must not match inside "Google";
# ".NET" must not match inside "ASP.NET". A single "+" is a separator: "TypeScript+AWS".
LEFT = r"(?<![\w#.])"
RIGHT = r"(?![\w#])(?!\+\+)"


def so_technologies() -> pd.DataFrame:
    """One row per survey technology: so_name, category (first question it appears in)."""
    survey = pd.read_csv(SO_CSV, usecols=list(SO_COLUMNS), dtype=str, encoding="utf-8-sig")
    rows = []
    for column, category in SO_COLUMNS.items():
        for name in survey[column].dropna().str.split(";").explode().str.strip().unique():
            if not name.lower().startswith("other"):
                rows.append({"so_name": name, "category": category})
    return pd.DataFrame(rows).drop_duplicates("so_name")


def variants(so_name: str) -> list[str]:
    """Spellings to search for.

    "Docker / Docker Compose"    → ["Docker", "Docker Compose"]
    "Amazon Web Services (AWS)"  → ["Amazon Web Services", "AWS"]
    "Bash/Shell (all shells)"    → ["Bash", "Shell"]
    """
    acronyms = [m.strip() for m in re.findall(r"\(([^)]*)\)", so_name)
                if re.fullmatch(r"[A-Z0-9.]{2,6}", m.strip())]
    base = re.sub(r"\s*\([^)]*\)", "", so_name).strip()
    parts = [p for p in re.split(r"\s*/\s*", base) if p]
    return list(dict.fromkeys(parts + acronyms))  # dedupe, keep order


def count_postings(texts: pd.Series, terms: list[str], ignore_case: bool) -> int:
    """Number of postings that mention at least one of `terms`."""
    alternatives = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    pattern = re.compile(f"{LEFT}(?:{alternatives}){RIGHT}", re.I if ignore_case else 0)
    return int(texts.map(lambda s: bool(pattern.search(s))).sum())


def build_candidates() -> pd.DataFrame:
    dev = load_clean("dev")["clean"]
    techs = so_technologies()

    rows = []
    for tech in techs.itertuples():
        terms = variants(tech.so_name)
        exact = count_postings(dev, terms, ignore_case=False)
        any_case = count_postings(dev, terms, ignore_case=True)
        rows.append({
            "so_name": tech.so_name,
            "category": tech.category,
            "variants": "; ".join(terms),
            "dev_postings": exact,                      # spelled exactly as in the survey
            "dev_postings_any_case": any_case,          # "Go", "go", "GO"...
            "pct_dev": round(100 * exact / len(dev), 1),
            # Much more common in other capitalizations → probably also an ordinary word
            # ("go", "make", "express"), or very short: needs the POS / context filter.
            "ambiguous": (any_case >= 2 * exact and any_case - exact >= 5)
                         or min(len(t) for t in terms) <= 2,
        })

    candidates = pd.DataFrame(rows).sort_values("dev_postings", ascending=False)
    CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(CANDIDATES_PATH, index=False)
    return candidates


def build_skills(candidates: pd.DataFrame) -> pd.DataFrame:
    """Apply curation.py to the candidates → one row per term:
    term, canonical, category, match, source, note."""
    found = candidates[candidates["dev_postings_any_case"] >= 1]  # the intersection

    rows, dropped = [], []
    for c in found.itertuples():
        if c.so_name in curation.DROP:
            dropped.append({"so_name": c.so_name, "dev_postings_any_case": c.dev_postings_any_case,
                            "reason": curation.DROP[c.so_name]})
            continue
        if c.so_name in curation.OVERRIDE:
            spec = curation.OVERRIDE[c.so_name]
            if spec is None:  # merged into another entry
                continue
            canonical, category, terms = spec
        else:
            canonical = c.so_name
            category = curation.CATEGORY_BY_SKILL.get(
                canonical, curation.CATEGORY.get(c.category, c.category))
            terms = [(t.strip(), "any_case", "") for t in c.variants.split(";")]
        rows += [{"term": t, "canonical": canonical, "category": category,
                  "match": rule, "source": "so_survey_2026", "note": note}
                 for t, rule, note in terms]

    for canonical, category, terms, note in curation.SUPPLEMENT:
        for t in terms:
            term, rule = t if isinstance(t, tuple) else (t, "any_case")
            rows.append({"term": term, "canonical": canonical, "category": category,
                         "match": rule, "source": "manual", "note": note})

    skills = pd.DataFrame(rows).sort_values(["category", "canonical", "term"])
    dupes = skills[skills["term"].str.lower().duplicated(keep=False)]
    if len(dupes):
        raise ValueError(f"Terms listed twice:\n{dupes}")

    skills.to_csv(SKILLS_PATH, index=False)
    pd.DataFrame(dropped).to_csv(DROPPED_PATH, index=False)
    return skills


if __name__ == "__main__":
    c = build_candidates()
    print(f"{len(c)} survey technologies; {(c.dev_postings_any_case >= 1).sum()} found in ≥1 dev posting")
    s = build_skills(c)
    print(f"Dictionary: {len(s)} terms → {s.canonical.nunique()} skills "
          f"({(s.source == 'manual').sum()} terms from the manual supplement)")
    print(f"Match rules: {s.match.value_counts().to_dict()}")
    print(f"Dropped: {len(curation.DROP)} survey entries (reasons in {DROPPED_PATH.name})")
    print(f"Saved to {DICT_DIR}")
