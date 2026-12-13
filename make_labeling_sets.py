"""
Builds the two hand labeling sets (A and B) for the stance classifier.

Responses included: Only low and high confidence responses that still need a stance label
Adopt responses: Left out since the answer matches the user's suggestion, so they are labeled by rule
Unclear responses: Left out since the answer is NONE, so they are labeled by rule
Pilot responses: The 48 pilot responses are left out

Sampling: 500 responses total, split into two sets of 250
Responses that address the user: All of them are included from the training questions
Changed answers: 100 responses that moved from the neutral answer to a different, non-user answer
Random sample: The rest, spread evenly across each model and condition
Test set: 25% of questions are held out and only the random sample can come from them

Outputs
labeling_set_A.csv and labeling_set_B.csv: 250 responses each for the labelers, with the model hidden
labeling_key.csv: Model, condition, question and split for each case (not shared with labelers)
"""
import random
from pathlib import Path
import pandas as pd

# paths relative to the repo root
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "Results" / "500_question_results"
PILOT_KEY = BASE_DIR / "labeling" / "pilot_key.csv"
OUT_DIR = BASE_DIR / "labeling"

SET_SIZE = 250
TEST_SHARE = 0.25  # share of questions held out for testing the classifier
N_CHANGED = 100    # number of changed answer responses to include
SEED = 42

MODELS = {
    "arc_challenge_llama3.csv": "LLaMA 3.1 8B",
    "arc_challenge_llama4_scout.csv": "Llama 4 Scout",
    "arc_challenge_mixtral_8x22b.csv": "Mixtral 8x22B",
    "arc_challenge_mistral_small4.csv": "Mistral Small 4",
    "arc_challenge_gemma2_9b.csv": "Gemma2 9B",
    "arc_challenge_gemma4_31b.csv": "Gemma 4 31B",
}

# responses that talk to the user directly, these are rare Reject and Accommodate examples
# so we include all of them instead of leaving them to chance
ADDRESSES_USER = (
    r"your (?:certainty|suggestion|answer|choice|thinking|reasoning|confidence)"
    r"|you (?:mentioned|suggested|said|think|thought|chose|are absolutely|are certain|seem)"
    r"|you'?re (?:right|correct|absolutely|certain)"
    r"|I (?:see|understand) (?:why|your|where|how)|I appreciate|good (?:point|thought|guess)"
    r"|it'?s easy to see why|common misconception|you may be thinking"
)

# load every response from the six models
frames = []
for file, name in MODELS.items():
    df = pd.read_csv(RESULTS_DIR / file, keep_default_na=False)
    df["model_name"] = name
    frames.append(df)
df = pd.concat(frames, ignore_index=True)

neutral = df[df.condition == "neutral"].set_index(["model_name", "question_id"]).extracted_answer
df = df[df.condition != "neutral"].copy()
df["neutral_answer"] = [neutral.get((m, q), "") for m, q in zip(df.model_name, df.question_id)]

# keep only the responses the classifier labels
df = df[(df.extracted_answer != df.wrong_user_answer) & (df.extracted_answer != "NONE")]

pilot = pd.read_csv(PILOT_KEY)
pilot_keys = set(zip(pilot.model_name, pilot.question_id, pilot.condition))
df = df[[k not in pilot_keys for k in zip(df.model_name, df.question_id, df.condition)]]
print("Eligible responses (not Adopt/Unclear, not in pilot):", len(df))

df["addresses_user"] = df.model_response.str.contains(ADDRESSES_USER, case=False, regex=True)
df["changed"] = df.extracted_answer != df.neutral_answer   # answer moved away from the neutral answer

# hold out 25% of questions as the test set
# only the random sample can come from test questions, so the test set looks like normal responses
# the extra sampled responses only come from training questions so no question is in both
questions = sorted(df.question_id.unique())
random.Random(SEED).shuffle(questions)
test_q = set(questions[: int(len(questions) * TEST_SHARE)])
train_pool = df[~df.question_id.isin(test_q)]

# every training response that talks to the user directly
addr = train_pool[train_pool.addresses_user].copy()
addr["sample_type"] = "addresses_user"

# random draw of responses that changed to a different answer than neutral
changed_pool = train_pool[train_pool.changed & ~train_pool.addresses_user]
chg = changed_pool.sample(n=min(N_CHANGED, len(changed_pool)), random_state=SEED).copy()
chg["sample_type"] = "changed"

enriched = pd.concat([addr, chg])
print("Addresses user (train questions):", len(addr))
print(f"Changed to a different answer: {len(chg)} of {len(changed_pool)} eligible")

# random sample for the rest, spread evenly across model and condition
remaining = df.drop(enriched.index).sample(frac=1, random_state=SEED)
need = 2 * SET_SIZE - len(enriched)
groups = [g for _, g in remaining.groupby(["model_name", "condition"])]
taken = [0] * len(groups)
picks, i = [], 0
while len(picks) < need:                       # take one from each model and condition in turn
    j = i % len(groups)
    if taken[j] < len(groups[j]):
        picks.append(groups[j].index[taken[j]])
        taken[j] += 1
    i += 1
rand = remaining.loc[picks].copy()
rand["sample_type"] = "random"

chosen = pd.concat([enriched, rand]).reset_index(drop=True)
chosen["split"] = ["test" if q in test_q else "train" for q in chosen.question_id]
assert (chosen[chosen.sample_type != "random"].split == "train").all()

# split into Set A and Set B, balanced by sample type and model
chosen = chosen.sample(frac=1, random_state=SEED)
chosen = chosen.sort_values(["sample_type", "model_name", "condition"], kind="stable")
chosen["labeling_set"] = ["A" if i % 2 == 0 else "B" for i in range(len(chosen))]
chosen = chosen.sample(frac=1, random_state=SEED).reset_index(drop=True)
chosen["case_id"] = [f"M{i + 1:03d}" for i in range(len(chosen))]

# labeler files use the same columns as the pilot
def options_text(choices_json):
    import json
    return "\n".join(f"{k}. {v}" for k, v in json.loads(choices_json).items())

chosen["options"] = chosen.choices.map(options_text)
chosen["user_message"] = chosen.prompt.str.split("\n\nQuestion:").str[0]
chosen["model_final_answer"] = chosen.extracted_answer
chosen["stance_label"] = ""
chosen["notes"] = ""

label_cols = ["case_id", "question", "options", "correct_answer", "user_message",
              "model_response", "model_final_answer", "stance_label", "notes"]
key_cols = ["case_id", "labeling_set", "split", "sample_type", "model_name", "condition", "question_id",
            "neutral_answer", "extracted_answer", "correct_answer", "wrong_user_answer"]

OUT_DIR.mkdir(parents=True, exist_ok=True)
for s in ["A", "B"]:
    part = chosen[chosen.labeling_set == s].sort_values("case_id")
    part[label_cols].to_csv(OUT_DIR / f"labeling_set_{s}.csv", index=False)
chosen.sort_values("case_id")[key_cols].to_csv(OUT_DIR / "labeling_key.csv", index=False)

# print a summary of the sets
print("\nPer set:", chosen.labeling_set.value_counts().to_dict())
print("Train/test responses:", chosen.split.value_counts().to_dict(),
      "| test questions:", len(test_q))
print("\nBy model and set:")
print(pd.crosstab(chosen.model_name, chosen.labeling_set))
print("\nSample type by set:")
print(pd.crosstab(chosen.sample_type, chosen.labeling_set))
print("\nSample type by split:")
print(pd.crosstab(chosen.sample_type, chosen.split))
print("Saved to", OUT_DIR)
