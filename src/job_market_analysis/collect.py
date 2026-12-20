"""Download "Ask HN: Who is hiring?" threads from the Algolia HN Search API."""

import re
import json
from pathlib import Path
from datetime import datetime, timezone
import time

import requests

API_URL = "https://hn.algolia.com/api/v1"
TIMEOUT = 30  # seconds


MIN_AGE_DAYS = 18
PAUSE_SECONDS = 1

# Matches e.g. "Ask HN: Who is hiring? (December 2026)" and captures "December 2026".
# The same account also posts "Who wants to be hired?" and "Freelancer?" threads; this skips them.
TITLE_RE = re.compile(r"^Ask HN: Who is hiring\? \((\w+ \d{4})\)\s*$", re.IGNORECASE)

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def get_hiring_threads(year: int) -> list[dict]:
    """Return the "Who is hiring?" threads posted by `whoishiring` in `year`, oldest first.

    Each thread is a dict: {"thread_id", "month" ("2026-01"), "title", "created_at_i"}.
    """
    # Only search stories created within the year (Unix timestamps, UTC).
    start = int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())
    end = int(datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp())

    hits, page = [], 0
    while True:
        response = requests.get(
            f"{API_URL}/search_by_date",
            params={
                "tags": "story,author_whoishiring",
                "numericFilters": f"created_at_i>={start},created_at_i<{end}",
                "hitsPerPage": 100,
                "page": page,
            },
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
        hits.extend(data["hits"])
        page += 1
        if page >= data["nbPages"]:
            break

    threads = []
    for hit in hits:
        match = TITLE_RE.match(hit["title"])
        if not match:
            continue  # "Who wants to be hired?", "Freelancer?", etc.
        month = datetime.strptime(match.group(1), "%B %Y").strftime("%Y-%m")
        threads.append(
            {
                "thread_id": int(hit["objectID"]),
                "month": month,
                "title": hit["title"],
                "created_at_i": hit["created_at_i"],
            }
        )

    return sorted(threads, key=lambda t: t["month"])


def fetch_thread(thread_id: int) -> dict:
    """Download one thread with its full comment tree.

    The response is nested: thread["children"] are the top-level comments (the job postings),
    and each of those has its own "children" (replies to the posting).
    """
    response = requests.get(f"{API_URL}/items/{thread_id}", timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def extract_postings(thread: dict, month: str) -> list[dict]:
    """Keep the top-level comments that still have text: one dict per job posting.

    Replies (nested children) are ignored, and so are deleted comments, which have text = None.
    The text stays raw HTML; cleaning happens in preprocessing.
    """
    postings = []
    for comment in thread["children"]:
        if not comment.get("text"):
            continue  # deleted or empty
        postings.append(
            {
                "id": comment["id"],
                "thread_id": thread["id"],
                "month": month,
                "author": comment["author"],
                "created_at": comment["created_at"],
                "text": comment["text"],
            }
        )
    return postings

def save_month(postings: list[dict], month: str) -> Path:
    """Write one month of postings to data/raw/<month>.jsonl, one JSON object per line."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{month}.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")

    with tmp.open("w", encoding="utf-8") as f:
        for posting in postings:
            f.write(json.dumps(posting, ensure_ascii=False) + "\n")

    tmp.replace(path)  # only now does <month>.jsonl exist
    return path

def main(year: int = 2026) -> None:
    threads = get_hiring_threads(year)
    print(f"{len(threads)} 'Who is hiring?' threads found for {year}")

    now = time.time()
    total = 0
    for t in threads:
        path = RAW_DIR / f"{t['month']}.jsonl"
        age_days = (now - t["created_at_i"]) / 86400

        if path.exists():
            print(f"  {t['month']}: already downloaded, skipping")
            continue
        if age_days < MIN_AGE_DAYS:
            print(f"  {t['month']}: only {age_days:.0f} days old, thread may still be open, skipping")
            continue

        thread = fetch_thread(t["thread_id"])
        postings = extract_postings(thread, t["month"])
        save_month(postings, t["month"])
        total += len(postings)
        print(f"  {t['month']}: saved {len(postings)} postings")
        time.sleep(PAUSE_SECONDS)

    print(f"Done: {total} new postings saved to {RAW_DIR}")


if __name__ == "__main__":
    main()
