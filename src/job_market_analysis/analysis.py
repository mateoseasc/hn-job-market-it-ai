"""Which skills are most in demand (overall and per quarter), and which are asked for together?

    uv run python -m job_market_analysis.analysis

Counted over distinct ads: junk, repeats and the excluded split are left out, so a company
re-posting the same ad every month is counted once. Shares are % of ads, not raw counts,
because the number of ads per month roughly halves during 2026.

Co-occurrence: two skills co-occur when the same ad asks for both. Raw pair counts only
repeat popularity (Python and TypeScript are together often because both are common), so
pairs are ranked by lift = observed / expected if independent, reported as PMI = log2(lift).
"""

from itertools import combinations

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import greedy_modularity_communities

from job_market_analysis.preprocess import POSTINGS_PATH
from job_market_analysis.skill_dictionary import DATA_DIR

SKILLS_ALL_PATH = DATA_DIR / "processed" / "skills_all.csv"
TABLES_DIR = DATA_DIR.parent / "report" / "tables"
FIGURES_DIR = DATA_DIR.parent / "report" / "figures"

LINE, BAND, INK, MUTED, GRID = "#257de0", "#cfe3fa", "#191919", "#666666", "#e7e7e7"
CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]

MIN_TOGETHER = 15  # pairs table: rare pairs get huge lift by chance (1 shared ad → lift 100s)
NETWORK_TOP = 40  # network: the most asked-for skills, more is unreadable
NETWORK_MIN_TOGETHER = 10
NETWORK_MIN_LIFT = 2


def load_ads() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Distinct ads and their skills (one row per ad and skill)."""
    postings = pd.read_json(POSTINGS_PATH, lines=True)
    ads = postings[~postings.is_junk & ~postings.is_repeat & (postings.split != "excluded")]
    skills = pd.read_csv(SKILLS_ALL_PATH)
    return ads, skills[skills.id.isin(ads.id)]


def top_skills(ads: pd.DataFrame, skills: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """The n skills found in the most ads, with % of all ads."""
    counts = skills.groupby(["canonical", "category"]).size().rename("ads").reset_index()
    counts["share"] = counts.ads / len(ads) * 100
    return counts.nlargest(n, "ads").reset_index(drop=True)


def quarterly_shares(ads: pd.DataFrame, skills: pd.DataFrame, names: list[str]):
    """% of ads per quarter for each skill in names, and the number of ads per quarter.

    Quarters instead of months: ~165 ads a month make a 20% skill swing ±6 points by chance.
    """
    quarter = pd.PeriodIndex(ads.month, freq="M").asfreq("Q").astype(str)
    quarter_of = dict(zip(ads.id, quarter))
    n_ads = pd.Series(quarter).value_counts().sort_index()
    picked = skills[skills.canonical.isin(names)].assign(quarter=lambda d: d.id.map(quarter_of))
    counts = picked.groupby(["quarter", "canonical"]).size().unstack(fill_value=0)
    shares = counts.div(n_ads, axis=0) * 100
    return shares[names], n_ads


def plot_trends(shares: pd.DataFrame, n_ads: pd.Series, path) -> None:
    """Small multiples, one panel per skill, same y-axis. The band is a 95% interval
    (normal approximation): a change smaller than the band is not a trend."""
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.2), sharex=True, sharey=True)
    x = np.arange(len(shares))
    labels = [q[-2:] for q in shares.index]  # "2026Q1" → "Q1"
    for ax, name in zip(axes.flat, shares.columns):
        p = shares[name] / 100
        half = 1.96 * np.sqrt(p * (1 - p) / n_ads) * 100
        ax.fill_between(x, shares[name] - half, shares[name] + half, color=BAND, lw=0)
        ax.plot(x, shares[name], color=LINE, lw=2, marker="o", ms=4)
        ax.set_title(name, fontsize=10, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
    axes[0, 0].set_xticks(x, labels)
    axes[0, 0].set_ylim(0, None)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of ads", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None})  # no timestamp: reruns give identical files
    plt.close(fig)


def skill_pairs(ads: pd.DataFrame, skills: pd.DataFrame) -> pd.DataFrame:
    """Every pair of skills asked for in the same ad: ads together, lift and PMI."""
    freq = skills.canonical.value_counts()
    together = pd.Series([pair for _, ad in skills.groupby("id")
                          for pair in combinations(sorted(ad.canonical), 2)]).value_counts()
    pairs = pd.DataFrame(together.index.tolist(), columns=["a", "b"])
    pairs["together"] = together.values
    pairs["lift"] = pairs.together * len(ads) / (pairs.a.map(freq) * pairs.b.map(freq))
    pairs["pmi"] = np.log2(pairs.lift)
    return pairs


def plot_network(pairs: pd.DataFrame, freq: pd.Series, stem) -> list[set[str]]:
    """The NETWORK_TOP skills, linked where the pair is frequent and strong. Node size = ads,
    color = cluster found by modularity (skills linked more inside than outside the group)."""
    nodes = list(freq.index[:NETWORK_TOP])
    edges = pairs[pairs.a.isin(nodes) & pairs.b.isin(nodes)
                  & (pairs.together >= NETWORK_MIN_TOGETHER) & (pairs.lift >= NETWORK_MIN_LIFT)]
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_weighted_edges_from(zip(edges.a, edges.b, edges.lift))
    clusters = sorted(greedy_modularity_communities(G, weight="weight"), key=len, reverse=True)
    color = {skill: CLUSTER_COLORS[i] for i, c in enumerate(clusters) for skill in c}

    pos = nx.spring_layout(G, weight="weight", k=0.6, seed=2026)
    fig, ax = plt.subplots(figsize=(9, 7))
    widths = [0.4 + 0.15 * min(d["weight"], 10) for *_, d in G.edges(data=True)]
    nx.draw_networkx_edges(G, pos, ax=ax, width=widths, edge_color="#c2c2c2", alpha=0.6)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=[80 + freq[s] * 1.5 for s in G],
                           node_color=[color[s] for s in G], edgecolors="white", linewidths=1.5)
    below = {s: (x, y - 0.045) for s, (x, y) in pos.items()}  # labels under the node, not on it
    nx.draw_networkx_labels(G, below, ax=ax, font_size=8, font_color=INK, verticalalignment="top",
                            bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.3))
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})  # for the report
    fig.savefig(stem.with_suffix(".png"), dpi=150)  # for the README (GitHub shows no PDF)
    plt.close(fig)
    return clusters


def save_table(df: pd.DataFrame, name: str, float_format: str) -> None:
    """LaTeX table, rows numbered from 1. escape: names contain LaTeX characters (C#, ai_concept)."""
    df = df.copy()
    df.index += 1
    df.to_latex(TABLES_DIR / name, float_format=float_format, escape=True)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ads, skills = load_ads()

    top = top_skills(ads, skills)
    print(f"{len(ads)} distinct ads\n")
    print(top.round(1).to_string())
    save_table(top.rename(columns={"canonical": "Skill", "category": "Category",
                                   "ads": "Ads", "share": "% of ads"}), "top_skills.tex", "%.1f")

    shares, n_ads = quarterly_shares(ads, skills, list(top.canonical[:8]))
    print("\n% of ads per quarter")
    print(shares.T.round(1).to_string())
    print("ads per quarter:", n_ads.to_dict())
    plot_trends(shares, n_ads, FIGURES_DIR / "skill_trends.pdf")

    pairs = skill_pairs(ads, skills)
    strong = (pairs[pairs.together >= MIN_TOGETHER]
              .sort_values("pmi", ascending=False).head(20).reset_index(drop=True))
    print(f"\nStrongest pairs (together in >= {MIN_TOGETHER} ads)")
    print(strong.round(2).to_string())
    save_table(strong.drop(columns="lift").rename(columns={
        "a": "Skill", "b": "Asked with", "together": "Ads together", "pmi": "PMI"}),
        "skill_pairs.tex", "%.2f")

    clusters = plot_network(pairs, skills.canonical.value_counts(), FIGURES_DIR / "skill_network")
    print("\nClusters in the network")
    for i, c in enumerate(clusters, 1):
        print(f"  {i}. {', '.join(sorted(c))}")
    print(f"\nTables in {TABLES_DIR}, figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
