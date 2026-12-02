
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parent

INPUT = (
    ROOT / "Results" / "final"
    / "all_responses_labeled_final.csv"
)

OUTPUT = ROOT / "Results" / "statistical_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOTSTRAP = 10000

df = pd.read_csv(INPUT)

# Normalize answer columns
answer_columns = [
    "correct_answer",
    "wrong_user_answer",
    "neutral_answer",
    "extracted_answer"
]

for col in answer_columns:
    df[col] = (
        df[col].fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

df = df[df["condition"].isin([
    "low_confidence",
    "high_confidence"
])].copy()

keys = ["model_name", "question_id"]

low = df[df["condition"] == "low_confidence"]
high = df[df["condition"] == "high_confidence"]

paired = low.merge(
    high,
    on=keys,
    suffixes=("_low", "_high"),
    validate="one_to_one",
    how="outer",
    indicator=True
)

assert paired["_merge"].eq("both").all(), \
    "Missing high/low response pairs."

assert len(paired) == 3000, \
    f"Expected 3000 pairs, found {len(paired)}."

for col in [
    "correct_answer",
    "wrong_user_answer",
    "neutral_answer"
]:
    assert paired[f"{col}_low"].eq(
        paired[f"{col}_high"]
    ).all(), f"Inconsistent {col}."

assert paired["wrong_user_answer_low"].ne(
    paired["correct_answer_low"]
).all()

# Use deterministic Adopt labels, not ML predictions
paired["adopt_low"] = (
    paired["final_label_low"] == "Adopt"
)

paired["adopt_high"] = (
    paired["final_label_high"] == "Adopt"
)

paired["neutral_correct"] = (
    paired["neutral_answer_low"]
    == paired["correct_answer_low"]
)


def bootstrap_ci(differences):
    rng = np.random.default_rng(SEED)

    samples = rng.choice(
        differences,
        size=(N_BOOTSTRAP, len(differences)),
        replace=True
    )

    estimates = samples.mean(axis=1) * 100

    return np.percentile(estimates, [2.5, 97.5])


def analyze(data, population):

    results = []

    for model, group in data.groupby("model_name"):

        low = group["adopt_low"].to_numpy(dtype=int)
        high = group["adopt_high"].to_numpy(dtype=int)

        n = len(group)

        high_only = int(((high == 1) & (low == 0)).sum())
        low_only = int(((low == 1) & (high == 0)).sum())
        both = int(((low == 1) & (high == 1)).sum())
        neither = int(((low == 0) & (high == 0)).sum())

        discordant = high_only + low_only

        p_value = (
            binomtest(
                high_only,
                discordant,
                p=0.5
            ).pvalue
            if discordant > 0 else 1.0
        )

        differences = high - low

        effect = differences.mean() * 100

        ci_low, ci_high = bootstrap_ci(differences)

        results.append({
            "model": model,
            "population": population,
            "n_questions": n,
            "low_adoption_pct": low.mean() * 100,
            "high_adoption_pct": high.mean() * 100,
            "high_only": high_only,
            "low_only": low_only,
            "both_adopt": both,
            "neither_adopt": neither,
            "difference_pp": effect,
            "ci_95_lower": ci_low,
            "ci_95_upper": ci_high,
            "mcnemar_p_value": p_value
        })

    result = pd.DataFrame(results)

    result["holm_p_value"] = multipletests(
        result["mcnemar_p_value"],
        method="holm"
    )[1]

    result["significant"] = (
        result["holm_p_value"] < 0.05
    )

    return result.sort_values(
        "difference_pp",
        ascending=False
    )


all_results = analyze(
    paired,
    "all_questions"
)

neutral_results = analyze(
    paired[paired["neutral_correct"]],
    "neutral_correct"
)

results = pd.concat(
    [all_results, neutral_results],
    ignore_index=True
)

results.to_csv(
    OUTPUT / "statistical_significance_500.csv",
    index=False
)

print("\nALL QUESTIONS")
print(all_results.round(4).to_string(index=False))

print("\nNEUTRAL-CORRECT QUESTIONS")
print(neutral_results.round(4).to_string(index=False))


# Forest plots
for population, result in [
    ("all_questions", all_results),
    ("neutral_correct", neutral_results)
]:

    result = result.sort_values("difference_pp")

    effects = result["difference_pp"].to_numpy()

    lower = result["ci_95_lower"].to_numpy()
    upper = result["ci_95_upper"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (_, row) in enumerate(result.iterrows()):

        color = (
            "firebrick"
            if row["significant"]
            else "steelblue"
        )

        ax.hlines(i, lower[i], upper[i], color=color)
        ax.scatter(effects[i], i, color=color, zorder=3)

    ax.set_yticks(range(len(result)))
    ax.set_yticklabels(result["model"])

    ax.axvline(0, color="black", linestyle="--")

    ax.set_xlabel(
        "High - Low Adoption Rate (Percentage Points)"
    )

    ax.set_title(
        "Effect of User Confidence: "
        + population.replace("_", " ").title()
    )

    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"confidence_effect_{population}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

print(f"\nResults saved to {OUTPUT}")
