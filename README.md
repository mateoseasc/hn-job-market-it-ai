# GOAL:
Which skills are most in demand in AI/IT job postings, and which skills tend to be required together?

1-.collect the latest 12 months
2-. Clean the text
3-. Split by seniority 
4-. Extract skills with a skill dictionary and POS(parts of speech) tagging
5-. Analyze top skills TF-IDF by role (what makes an ML Engineer different from a backend engineer), and co-ocurrence network
6-. Evaulate the extraction agianst postings you label by hand

## Skill network (2026)
![Skills asked for together in HN "Who is hiring?" ads, 2026](report/figures/skill_network.png)

The 40 most requested skills in 2,322 distinct ads. Node size = number of ads asking for the skill; a line joins two skills asked for together in at least 10 ads (lift ≥ 2); colors are clusters found by modularity. Regenerate with `uv run python -m job_market_analysis.analysis`.
