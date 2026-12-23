"""Preprocessing: raw HN HTML → clean text without personal data.

So far: HTML cleanup and email/URL removal (developed and checked in the exploration notebook).
Still to come: header/body split, short-posting filter, duplicates, role and seniority.
"""

import html
import re
import unicodedata

import pandas as pd

from job_market_analysis.split import SPLIT_PATH, load_raw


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
