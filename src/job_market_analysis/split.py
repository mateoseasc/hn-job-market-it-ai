"""Hold out a random test set of postings, before any work on the skill dictionary.

The test set is used only at the very end, to evaluate skill extraction against hand labels.
Everything else (dictionary, aliases, rules) is developed on the development set.

Repeat postings: companies often post the same text every month. If a test posting had a
near-copy in the development set, we would effectively see it while building the dictionary.
So every other posting by a test posting's author, and every exact copy of its text, is
marked "excluded": it belongs to neither set.

The split is written once to data/splits/split.csv and never regenerated, so it stays fixed.
"""

import argparse

import pandas as pd

from job_market_analysis.collect import RAW_DIR

SPLIT_PATH = RAW_DIR.parent / "splits" / "split.csv"
TEST_SIZE = 80
SEED = 2026
PREFIX_CHARS = 300  # two postings starting with the same 300 characters count as copies


def load_raw() -> pd.DataFrame:
    """Load every month in data/raw/ into one DataFrame."""
    files = sorted(RAW_DIR.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No raw data in {RAW_DIR}. Run collect first.")
    return pd.concat([pd.read_json(p, lines=True) for p in files], ignore_index=True)


def make_split(df: pd.DataFrame, n_test: int = TEST_SIZE, seed: int = SEED) -> pd.DataFrame:
    """Return a DataFrame with columns id, split ("test" | "dev" | "excluded").

    Test postings are drawn at random, at most one per author, so the test set has
    n_test distinct jobs instead of the same company's posting several times.
    """
    shuffled = df.sample(frac=1, random_state=seed)

    test_ids, test_authors = [], set()
    for row in shuffled.itertuples():
        if row.author not in test_authors:
            test_ids.append(row.id)
            test_authors.add(row.author)
        if len(test_ids) == n_test:
            break

    prefix = df["text"].str[:PREFIX_CHARS]
    test_prefixes = set(prefix[df["id"].isin(test_ids)])

    split = pd.Series("dev", index=df.index)
    split[df["author"].isin(test_authors) | prefix.isin(test_prefixes)] = "excluded"
    split[df["id"].isin(test_ids)] = "test"

    return pd.DataFrame({"id": df["id"], "split": split}).sort_values("id")


def main(force: bool = False) -> None:
    if SPLIT_PATH.exists() and not force:
        print(f"{SPLIT_PATH} already exists; the split is fixed. Use --force to redo it.")
        return

    df = load_raw()
    split = make_split(df)
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLIT_PATH, index=False)

    print(split["split"].value_counts().to_string())
    print(f"Saved to {SPLIT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite an existing split")
    main(force=parser.parse_args().force)
