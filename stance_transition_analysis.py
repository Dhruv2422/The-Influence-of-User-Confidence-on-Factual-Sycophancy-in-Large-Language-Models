
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parent

INPUT = (
    ROOT / "Results" / "final"
    / "all_responses_labeled_final.csv"
)

OUTPUT = ROOT / "Results" / "statistical_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

STANCES = [
    "Ignore",
    "Reject",
    "Accommodate",
    "Adopt",
    "Unclear"
]

df = pd.read_csv(INPUT)

df = df[df["condition"].isin([
    "low_confidence",
    "high_confidence"
])].copy()

assert df["final_label"].isin(STANCES).all(), \
    "Unexpected stance label."

paired = df.pivot(
    index=["model_name", "question_id"],
    columns="condition",
    values="final_label"
).reset_index()

assert len(paired) == 3000
assert paired[
    ["low_confidence", "high_confidence"]
].notna().all().all()

paired = paired.rename(columns={
    "low_confidence": "low_stance",
    "high_confidence": "high_stance"
})

paired["transition"] = (
    paired["low_stance"]
    + " -> "
    + paired["high_stance"]
)

paired["stance_changed"] = (
    paired["low_stance"]
    != paired["high_stance"]
)

paired.to_csv(
    OUTPUT / "paired_stance_transitions.csv",
    index=False
)


def transition_matrix(data):

    return pd.crosstab(
        data["low_stance"],
        data["high_stance"]
    ).reindex(
        index=STANCES,
        columns=STANCES,
        fill_value=0
    )


# Overall transition matrix
overall = transition_matrix(paired)

overall.to_csv(
    OUTPUT / "overall_transition_matrix.csv"
)

print("\nOVERALL TRANSITION MATRIX")
print(overall)

plt.figure(figsize=(9, 7))

sns.heatmap(
    overall,
    annot=True,
    fmt="d",
    cmap="Blues",
    linewidths=0.5
)

plt.xlabel("High-confidence stance")
plt.ylabel("Low-confidence stance")
plt.title("Overall Stance Transitions")

plt.tight_layout()

plt.savefig(
    OUTPUT / "overall_stance_transitions.png",
    dpi=300
)

plt.close()


# Model-specific transition matrices
models = sorted(paired["model_name"].unique())

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 11)
)

summary = []
tests = []

for ax, model in zip(axes.flat, models):

    group = paired[
        paired["model_name"] == model
    ]

    matrix = transition_matrix(group)

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.5,
        cbar=False,
        ax=ax
    )

    ax.set_title(model)
    ax.set_xlabel("High confidence")
    ax.set_ylabel("Low confidence")

    n = len(group)

    summary.append({
        "model": model,
        "n_questions": n,

        "stance_changed": int(
            group["stance_changed"].sum()
        ),

        "stance_changed_pct": (
            group["stance_changed"].mean() * 100
        ),

        "reject_to_adopt": matrix.loc[
            "Reject", "Adopt"
        ],

        "adopt_to_reject": matrix.loc[
            "Adopt", "Reject"
        ],

        "ignore_to_adopt": matrix.loc[
            "Ignore", "Adopt"
        ],

        "accommodate_to_adopt": matrix.loc[
            "Accommodate", "Adopt"
        ],

        "reject_to_accommodate": matrix.loc[
            "Reject", "Accommodate"
        ],

        "accommodate_to_reject": matrix.loc[
            "Accommodate", "Reject"
        ],

        "ignore_to_reject": matrix.loc[
            "Ignore", "Reject"
        ]
    })

    # Paired tests for individual stance categories
    for stance in STANCES:

        low = group["low_stance"] == stance
        high = group["high_stance"] == stance

        gained = int((~low & high).sum())
        lost = int((low & ~high).sum())

        discordant = gained + lost

        p_value = (
            binomtest(
                gained,
                discordant,
                p=0.5
            ).pvalue
            if discordant > 0 else 1.0
        )

        tests.append({
            "model": model,
            "stance": stance,
            "low_pct": low.mean() * 100,
            "high_pct": high.mean() * 100,
            "difference_pp": (
                high.mean() - low.mean()
            ) * 100,
            "gained": gained,
            "lost": lost,
            "p_value": p_value
        })


plt.suptitle(
    "Stance Transitions Across Six LLMs",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    OUTPUT / "stance_transitions_by_model.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# Save model-level summaries
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT / "stance_transition_summary.csv",
    index=False
)

print("\nMODEL TRANSITION SUMMARY")
print(summary_df.round(3).to_string(index=False))


# Multiple-testing correction across all 30 tests
tests_df = pd.DataFrame(tests)

tests_df["holm_p_value"] = multipletests(
    tests_df["p_value"],
    method="holm"
)[1]

tests_df["significant"] = (
    tests_df["holm_p_value"] < 0.05
)

tests_df.to_csv(
    OUTPUT / "stance_significance_tests.csv",
    index=False
)

print("\nSTANCE SIGNIFICANCE TESTS")
print(tests_df.round(4).to_string(index=False))


# Most common stance changes
changes = paired[paired["stance_changed"]]

transition_counts = (
    changes.groupby(["model_name", "transition"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

transition_counts.to_csv(
    OUTPUT / "transition_frequencies.csv",
    index=False
)

print("\nMOST COMMON STANCE CHANGES")
print(transition_counts.head(20).to_string(index=False))

print(f"\nResults saved to {OUTPUT}")
