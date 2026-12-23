"""Preprocessing: raw HN HTML → clean postings ready for skill extraction and analysis.

    uv run python -m job_market_analysis.preprocess

For every posting (all splits): clean text without HTML or personal data, and two flags that the analysis uses to choose which postings to count:
    is_junk    not a job ad: top-level comments like "What about europe" (< MIN_WORDS words)
    is_repeat  the same ad reposted: same author and ≥ REPEAT_SIMILARITY word overlap with an
               earlier posting. Rewritten ads (new roles, new requirements) are not repeats.
"""

import html
import re
import unicodedata

import pandas as pd

from job_market_analysis.split import SPLIT_PATH, load_raw

POSTINGS_PATH = SPLIT_PATH.parents[1] / "processed" / "postings.jsonl"
MIN_WORDS = 10
REPEAT_SIMILARITY = 0.7  # Jaccard overlap of word sets; checked by reading pairs around it


def clean_text(raw: str) -> str:
    """Turn HN's HTML into plain text, keeping paragraphs, case and punctuation.

    HN only produces <p>, <a>, <i>, <pre> and <code>, and escapes every "<" a user types
    as &lt;. So tags are removed BEFORE unescaping: otherwise user text such as
    "name <at> company.com" would turn into a fake tag and be deleted.

    No lowercasing, punctuation or stopword removal: skill names depend on them
    ("Go" vs "go", "C++", "Ruby on Rails"). Case-insensitive matching happens later.
    """
    t = raw.replace("<p>", "\n\n")               # paragraph breaks
    t = re.sub(r"<a [^>]*>(.*?)</a>", r"\1", t)  # links → their visible text
    t = re.sub(r"<[^>]+>", "", t)                # remaining tags: i, pre, code
    t = html.unescape(t)                         # &#x27; → '   &#x2F; → /   &amp; → &
    t = unicodedata.normalize("NFKC", t)         # non-breaking spaces, full-width letters → standard
    t = re.sub(r"[ \t]+", " ", t)                # runs of spaces → one space
    t = re.sub(r" *\n *", "\n", t)               # no spaces around line breaks
    t = re.sub(r"\n{3,}", "\n\n", t)             # at most one blank line between paragraphs
    return t.strip()


URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)

AT = r"(?:\s*[\[\(\{<]\s*at\s*[\]\)\}>]\s*|\s*>at<\s*)"   # [at] (at) {at} <at> >at<
DOT = r"(?:\s*\.\s*|\s*[\[\(\{<]\s*dot\s*[\]\)\}>]\s*)"   # .  [dot] (dot) <dot>
EMAIL_RE = re.compile(
    r"[\w.+<>-]+@[\w-]+(?:\.[\w-]+)+"                 # name@company.com
    rf"|[\w.+-]+{AT}[\w-]+(?:{DOT}[\w-]+)+"           # name [at] company [dot] com
    r"|[\w.+-]+\s+at\s+[\w-]+(?:\s+dot\s+[\w-]+)+"    # name at company dot com
    r"|[\w.+-]+\s+at\s+[\w-]+(?:\.[\w-]+)+"           # name at company.com (catches a few false positives)
    r"|\([^)]*\)\s*@[\w-]+(?:\.[\w-]+)+",             # (my HN username)@company.com
    re.I,
)


def remove_pii(text: str) -> str:
    """Replace URLs with [URL] and email addresses (including disguised ones) with [EMAIL]."""
    text = URL_RE.sub("[URL]", text)  # URLs first: some contain "@" (e.g. medium.com/@user)
    return EMAIL_RE.sub("[EMAIL]", text)


def load_clean(split: str | None = "dev") -> pd.DataFrame:
    """Load the raw postings of one split ("dev", "test", "excluded", or None for all)
    and add a `clean` column. The raw HTML column is dropped."""
    df = load_raw().merge(pd.read_csv(SPLIT_PATH), on="id")
    if split is not None:
        df = df[df["split"] == split]
    df = df.assign(clean=df["text"].map(clean_text).map(remove_pii))
    return df.drop(columns=["text"]).reset_index(drop=True)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def flag_repeats(df: pd.DataFrame) -> pd.Series:
    """True for postings that repeat an earlier posting by the same author (Jaccard ≥ threshold)."""
    is_repeat = pd.Series(False, index=df.index)
    for _, group in df.sort_values("created_at").groupby("author"):
        seen = []
        for idx in group.index:
            words = _words(df.at[idx, "clean"])
            if any(len(words & s) / len(words | s) >= REPEAT_SIMILARITY for s in seen if words | s):
                is_repeat[idx] = True
            seen.append(words)
    return is_repeat


def build_postings() -> pd.DataFrame:
    """All postings, cleaned and flagged. Saved to POSTINGS_PATH."""
    df = load_clean(split=None)
    df["n_words"] = df["clean"].str.split().str.len()
    df["is_junk"] = df["n_words"] < MIN_WORDS
    df["is_repeat"] = flag_repeats(df)

    POSTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(POSTINGS_PATH, orient="records", lines=True, force_ascii=False, date_format="iso")
    return df


if __name__ == "__main__":
    df = build_postings()
    keep = ~df["is_junk"] & ~df["is_repeat"]
    print(f"{len(df)} postings | junk: {df.is_junk.sum()} | repeats: {df.is_repeat.sum()} | "
          f"distinct job ads: {keep.sum()}")
    print("Distinct ads per split:", df[keep].split.value_counts().to_dict())
    print(f"Saved to {POSTINGS_PATH}")
