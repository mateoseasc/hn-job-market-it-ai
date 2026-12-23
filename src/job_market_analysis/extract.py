"""Extract skills from postings: dictionary lookup + POS check + context rules.

    uv run python -m job_market_analysis.extract          # all postings → skills_all.csv

Applying the dictionary to test postings is not leakage: nothing is tuned on them.

1. Dictionary lookup: every term in skills.csv, as regular expressions with the boundaries
   from skill_dictionary.py ("C" not inside "C++", "Go" not inside "Google"). Regex instead
   of spaCy's PhraseMatcher because spaCy's tokenizer glues lists like "Typescript+AWS" or
   "Go|Rust" into one token, which a token-based matcher would miss.
   Where matches overlap, the longest wins ("React Native" over "React").
2. POS check for `exact_pos` terms (Go, Swift, Express, Julia), which are matched
   case-sensitively, so the lowercase verb "go" never matches. A match is kept if it sits in
   a list ("Python, Go, Rust", "in Go") or in the middle of a sentence, where a capital letter
   marks a name ("we use Go"). Only at the start of a sentence, where capitalization carries no
   information, spaCy's POS tag decides: PROPN/NOUN is kept ("Go for it" → VERB is dropped).
3. Context rules for known false positives: "Series C", "C-level", "R&D", "Phoenix, AZ",
   "ex-OpenAI".

Output: data/processed/skills_<split>.csv, one row per (posting, skill), with the term matched.
No posting text is saved.
"""

import re

import pandas as pd
import spacy

from job_market_analysis.preprocess import load_clean
from job_market_analysis.skill_dictionary import DATA_DIR, LEFT, RIGHT, SKILLS_PATH

OUT_DIR = DATA_DIR / "processed"

POS_OK = {"PROPN", "NOUN"}
LIST_CHARS = set(",/()+|:;&")
LIST_WORDS = {"in", "with", "using"}


def load_dictionary() -> pd.DataFrame:
    return pd.read_csv(SKILLS_PATH, keep_default_na=False)


def _alternation(terms) -> str:
    # Longest first, so at any position the regex prefers "React Native" over "React".
    return "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))


class SkillExtractor:
    def __init__(self, skills: pd.DataFrame | None = None):
        skills = load_dictionary() if skills is None else skills
        any_case = skills[skills["match"] == "any_case"]
        exact = skills[skills["match"] != "any_case"]

        self.any_case_re = re.compile(f"{LEFT}(?:{_alternation(any_case['term'])}){RIGHT}", re.I)
        self.exact_re = re.compile(f"{LEFT}(?:{_alternation(exact['term'])}){RIGHT}")
        self.any_case_rows = {r.term.lower(): r for r in any_case.itertuples()}
        self.exact_rows = {r.term: r for r in exact.itertuples()}

        # Only the tagger is needed (attribute_ruler turns its tags into POS); the rest is off.
        self.nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])

    # --- step 1: dictionary lookup -------------------------------------------------------
    def find_matches(self, text: str) -> list[dict]:
        found = []
        for m in self.any_case_re.finditer(text):
            found.append((m.start(), m.end(), self.any_case_rows[m.group().lower()]))
        for m in self.exact_re.finditer(text):
            found.append((m.start(), m.end(), self.exact_rows[m.group()]))

        # Overlaps: keep the longest match, then the earliest.
        found.sort(key=lambda f: (f[0], -(f[1] - f[0])))
        matches, last_end = [], -1
        for start, end, row in found:
            if start >= last_end:
                matches.append({"start": start, "end": end, "term": text[start:end],
                                "canonical": row.canonical, "category": row.category,
                                "match": row.match})
                last_end = end
        return matches

    # --- step 3: context rules -------------------------------------------------------------
    @staticmethod
    def is_false_positive(m: dict, text: str) -> bool:
        before = text[max(0, m["start"] - 10):m["start"]]
        after = text[m["end"]:m["end"] + 10]
        if before.lower().endswith("ex-"):                          # "ex-OpenAI founders"
            return True
        if m["canonical"] == "C":
            return bool(re.search(r"(Series|Type|USB)[\s-]$", before)
                        or re.match(r"-(level|suite|corp)", after, re.I))
        if m["canonical"] == "R":
            return bool(re.match(r"\s?&\s?D", after))               # "R&D"
        if m["canonical"] == "Phoenix":
            return bool(re.match(r",?\s*(AZ|Arizona)\b", after))
        return False

    # --- step 2: POS check -------------------------------------------------------------------
    @staticmethod
    def passes_pos(m: dict, text: str, doc) -> bool:
        prev_char = text[:m["start"]].rstrip()[-1:]
        next_char = text[m["end"]:].lstrip()[:1]
        prev_word = text[:m["start"]].split()[-1:] or [""]
        if prev_char in LIST_CHARS or next_char in LIST_CHARS or prev_word[0].lower() in LIST_WORDS:
            return True
        # Mid-sentence, a capital letter means a name ("we use Go"): verbs aren't capitalized
        # there. Only at the start of a sentence, where everything is capitalized, does POS decide.
        prev_text = text[:m["start"]].rstrip(" \t")
        sentence_start = prev_text == "" or prev_text[-1] in ".!?\n•*-"
        if not sentence_start:
            return True
        span = doc.char_span(m["start"], m["end"], alignment_mode="expand")
        return span is not None and span[0].pos_ in POS_OK

    # --- all steps --------------------------------------------------------------------------
    def extract(self, texts: list[str]) -> tuple[list[list[dict]], dict]:
        """For each text, the list of kept matches. Also returns how many matches each
        step removed, for the report."""
        removed = {"context_rule": 0, "pos_check": 0}
        results = []
        for text in texts:
            kept = []
            for m in self.find_matches(text):
                if self.is_false_positive(m, text):
                    removed["context_rule"] += 1
                else:
                    kept.append(m)
            results.append(kept)

        # The tagger only runs on postings that contain an exact_pos term.
        need_pos = [i for i, ms in enumerate(results) if any(m["match"] == "exact_pos" for m in ms)]
        for i, doc in zip(need_pos, self.nlp.pipe((texts[i] for i in need_pos), batch_size=64)):
            kept = []
            for m in results[i]:
                if m["match"] != "exact_pos" or self.passes_pos(m, texts[i], doc):
                    kept.append(m)
                else:
                    removed["pos_check"] += 1
            results[i] = kept
        return results, removed


def extract_split(split: str | None = None) -> pd.DataFrame:
    """Extract skills for one split ("dev", "test", "excluded") or, with None, all postings."""
    name = split or "all"
    df = load_clean(split)
    results, removed = SkillExtractor().extract(df["clean"].tolist())

    rows = [{"id": pid, "month": month, "canonical": m["canonical"], "category": m["category"],
             "term": m["term"]}
            for pid, month, ms in zip(df["id"], df["month"], results) for m in ms]
    skills = (pd.DataFrame(rows)
              .drop_duplicates(["id", "canonical"])          # a skill counts once per posting
              .sort_values(["id", "canonical"]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    skills.to_csv(OUT_DIR / f"skills_{name}.csv", index=False)

    per_posting = skills.groupby("id").size().reindex(df["id"], fill_value=0)
    print(f"{name}: {len(df)} postings | with ≥1 skill: {(per_posting > 0).mean():.1%} | "
          f"median skills per posting: {per_posting.median():.0f}")
    print(f"Removed by context rules: {removed['context_rule']} | by POS check: {removed['pos_check']}")
    print(f"Saved to {OUT_DIR / f'skills_{name}.csv'}")
    return skills


if __name__ == "__main__":
    extract_split()
