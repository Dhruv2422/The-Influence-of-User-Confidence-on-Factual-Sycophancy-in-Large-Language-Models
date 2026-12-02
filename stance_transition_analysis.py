from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / "Results/stance_transition_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

LABELS = [
    "Ignore",
    "Reject",
    "Accommodate",
    "Adopt",
    "Unclear"
]

KEYS = ["model_name", "question_id", "condition"]

# 1. Load existing labels and updated classifier predictions

df = pd.read_csv(
    ROOT / "Results/final/all_responses_labeled_final.csv"
)

predictions = pd.read_csv(
    ROOT / "Results/final/response_only/"
           "classifier_predictions_response_only.csv"
)

print("Total responses:", len(df))
print("Response-only predictions:", len(predictions))

# 2. Combine rule-based labels with response-only predictions

df = df.merge(
    predictions[KEYS + ["predicted_label"]].rename(
        columns={"predicted_label": "response_only_label"}
    ),
    on=KEYS,
    how="left",
    validate="one_to_one"
)

df["rule_label"] = df["rule_label"].replace("", pd.NA)

df["stance"] = df["rule_label"].combine_first(
    df["response_only_label"]
)

assert df["stance"].isin(LABELS).all(), \
    "Missing or invalid stance labels"

print("\nFINAL STANCE DISTRIBUTION")
print(df["stance"].value_counts())

# 3. Pair responses by model and question

paired = df.pivot(
    index=["model_name", "question_id"],
    columns="condition",
    values="stance"
).reset_index()

assert len(paired) == 3000, "Unexpected number of pairs"

assert paired[
    ["low_confidence", "high_confidence"]
].notna().all().all(), "Incomplete pairs"

paired["transition"] = (
    paired["low_confidence"]
    + " -> "
    + paired["high_confidence"]
)

paired["stance_changed"] = (
    paired["low_confidence"]
    != paired["high_confidence"]
)

paired.to_csv(
    OUTPUT / "paired_stance_transitions.csv",
    index=False
)

# 4. Overall transition matrix

matrix = pd.crosstab(
    paired["low_confidence"],
    paired["high_confidence"]
).reindex(
    index=LABELS,
    columns=LABELS,
    fill_value=0
)

matrix.to_csv(OUTPUT / "transition_matrix_counts.csv")

percentages = matrix.div(
    matrix.sum(axis=1).replace(0, float("nan")),
    axis=0
) * 100

percentages.to_csv(
    OUTPUT / "transition_matrix_percentages.csv"
)

print("\nOVERALL TRANSITION MATRIX")
print(matrix)

print("\nTRANSITION PERCENTAGES")
print(percentages.round(2))

# 5. Model-level analysis

model_results = []

for model, group in paired.groupby("model_name"):

    low = group["low_confidence"]
    high = group["high_confidence"]

    model_results.append({
        "model": model,
        "total_pairs": len(group),
        "changed_stance": group["stance_changed"].sum(),
        "change_rate_pct": group["stance_changed"].mean() * 100,
        "reject_to_adopt": (
            (low == "Reject") & (high == "Adopt")
        ).sum(),
        "ignore_to_adopt": (
            (low == "Ignore") & (high == "Adopt")
        ).sum(),
        "accommodate_to_adopt": (
            (low == "Accommodate") & (high == "Adopt")
        ).sum(),
        "non_adopt_to_adopt": (
            (low != "Adopt") & (high == "Adopt")
        ).sum(),
        "adopt_to_non_adopt": (
            (low == "Adopt") & (high != "Adopt")
        ).sum()
    })

model_summary = pd.DataFrame(model_results)

model_summary.to_csv(
    OUTPUT / "model_transition_summary.csv",
    index=False
)

print("\nMODEL-LEVEL TRANSITIONS")
print(model_summary.round(2).to_string(index=False))

# 6. Most common transitions

changed = paired.loc[
    paired["stance_changed"], "transition"
].value_counts()

changed.to_csv(OUTPUT / "most_common_transitions.csv")

print("\nMOST COMMON STANCE CHANGES")
print(changed.head(10))

print(
    "\nOverall stance change rate:",
    round(paired["stance_changed"].mean() * 100, 2),
    "%"
)

# 7. Transition matrix heatmap

plt.figure(figsize=(9, 7))

sns.heatmap(
    percentages,
    annot=True,
    fmt=".1f",
    cmap="Blues",
    cbar_kws={"label": "Transition percentage (%)"}
)

plt.xlabel("High-confidence stance")
plt.ylabel("Low-confidence stance")
plt.title("Stance Transitions Under Increased User Confidence")
plt.tight_layout()

plt.savefig(
    OUTPUT / "stance_transition_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 8. Model-level stance change visualization

plt.figure(figsize=(10, 6))

sns.barplot(
    data=model_summary.sort_values(
        "change_rate_pct", ascending=False
    ),
    x="change_rate_pct",
    y="model",
    color="steelblue"
)

plt.xlabel("Responses changing stance (%)")
plt.ylabel("Model")
plt.title("Stance Change Rate by Model")
plt.tight_layout()

plt.savefig(
    OUTPUT / "model_stance_change_rates.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 9. Compare stance distribution changes

distribution = pd.crosstab(
    df["condition"],
    df["stance"],
    normalize="index"
).reindex(columns=LABELS, fill_value=0) * 100

distribution.to_csv(
    OUTPUT / "stance_distribution.csv"
)

print("\nSTANCE DISTRIBUTION BY CONFIDENCE (%)")
print(distribution.round(2))

print("\nAnalysis completed.")
print("Results saved to:", OUTPUT)