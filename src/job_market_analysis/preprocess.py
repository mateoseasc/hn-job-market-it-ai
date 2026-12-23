"""Preprocessing: raw HN HTML → clean postings ready for skill extraction and analysis.

    uv run python -m job_market_analysis.preprocess

For every posting (all splits): clean text without HTML or personal data, header/body split,
and two flags that the analysis uses to choose which postings to count:
    is_junk    not a job ad: top-level comments like "What about europe" (< MIN_WORDS words)
    is_repeat  the same ad reposted: same author and ≥ REPEAT_SIMILARITY word overlap with an
               earlier posting. Rewritten ads (new roles, new requirements) are not repeats.
Roles (multi-label) come from keyword patterns in the header, falling back to the start of the
body when the header names none. Seniority comes from the header only.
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


def split_header(text: str) -> tuple[str, str]:
    """First line → header ("Company | Role | Location | ..."), the rest → body.
    Postings without line breaks are all header."""
    header, _, body = text.partition("\n")
    return header.strip(), body.strip()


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


# Roles: keyword patterns, searched in the header first (the body often mentions other roles
# when describing the team). A posting can have several roles.
ROLE_PATTERNS = {
    # Role phrases only: a company that builds "AI" products isn't hiring an ML role by that alone.
    "ml_ai": r"\b(machine learning|ML|MLE|MLOps|AI (?:engineer|researcher|scientist|research|infrastructure)s?"
             r"|applied (?:AI|ML|scientists?)|LLM engineers?|research (?:scientist|engineer)s?"
             r"|deep learning|computer vision|NLP)\b",
    "data": r"\b(data (?:scientist|engineer|analyst|platform)s?|analytics engineers?|data science)\b",
    "backend": r"\b(back[- ]?end|server[- ]side|API engineers?|distributed systems)\b",
    "frontend": r"\b(front[- ]?end|UI engineers?|web (?:developer|engineer)s?)\b",
    "fullstack": r"\b(full[- ]?stack)\b",
    "infra_devops": r"\b(dev ?ops|SREs?|site reliability|infrastructure|infra|platform engineer(?:ing|s)?|cloud engineers?)\b",
    "mobile": r"\b(iOS|android|mobile)\b",
    "security": r"\b(security|appsec)\b",
    "embedded_hardware": r"\b(embedded|firmware|hardware|FPGA|electrical engineers?|robotics)\b",
    "product_design": r"\b((?:product|program|project) managers?|PM|TPM|product designers?|designers?|UX|UI/UX)\b",
    "non_engineering": r"\b(sales|marketing|account executives?|recruiters?|operations|customer success|GTM"
                       r"|go[- ]to[- ]market|business development|finance|accounting)\b",
    "software_engineer": r"\b(software engineers?|SWEs?|software developers?|developers?|engineers?|programmers?)\b",
}
ROLE_RE = {role: re.compile(p, re.I if role not in {"ml_ai", "product_design"} else 0)
           for role, p in ROLE_PATTERNS.items()}

SENIORITY_PATTERNS = {
    "intern": r"\b(interns?|internships?|co-?op)\b",
    "junior": r"\b(junior|jr\.?|entry[- ]level|new grads?|graduates?|early[- ]career)\b",
    "senior": r"\b(senior|sr\.?|staff|principal|lead|head of|director|VP)\b",
}
SENIORITY_RE = {level: re.compile(p, re.I) for level, p in SENIORITY_PATTERNS.items()}
BODY_CHARS = 400  # fallback: how much of the body to search when the header names no role


def _find(patterns: dict, text: str) -> list[str]:
    return [name for name, rx in patterns.items() if rx.search(text)]


def detect_roles(header: str, body: str) -> list[str]:
    """Role categories named in the header, else in the start of the body. The generic
    "software_engineer" is only kept when no specific role was found."""
    roles = _find(ROLE_RE, header) or _find(ROLE_RE, body[:BODY_CHARS])
    specific = [r for r in roles if r != "software_engineer"]
    return specific or roles


def detect_seniority(header: str) -> list[str]:
    """Seniority levels named in the header; [] if none. Header only: in the body, words like
    "lead" and "staff" are usually verbs or nouns ("you'll lead projects", "our staff")."""
    return _find(SENIORITY_RE, header)


def build_postings() -> pd.DataFrame:
    """All postings, cleaned, split into header/body and flagged. Saved to POSTINGS_PATH."""
    df = load_clean(split=None)
    df[["header", "body"]] = df["clean"].map(split_header).tolist()
    df["n_words"] = df["clean"].str.split().str.len()
    df["is_junk"] = df["n_words"] < MIN_WORDS
    df["is_repeat"] = flag_repeats(df)
    df["roles"] = [detect_roles(h, b) for h, b in zip(df["header"], df["body"])]
    df["seniority"] = df["header"].map(detect_seniority)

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
