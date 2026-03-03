import os
import pandas as pd
from sklearn.model_selection import StratifiedKFold
# You need to get data from dementiabank https://talkbank.org/dementia/

# ==============================
# Configuration
# ==============================
INPUT_FILE = "datasets/adress/train.tsv"
OUTPUT_BASE_DIR = "datasets/adress/"
N_FOLD = 5
RANDOM_STATE = 42

# ==============================
# Load data
# ==============================
df = pd.read_csv(INPUT_FILE, sep='\t', encoding='utf-8')

# Check required columns
required_columns = ["text", "label", "label_text"]
for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

# ==============================
# Stratified 5-Fold Split
# ==============================
skf = StratifiedKFold(
    n_splits=N_FOLD,
    shuffle=True,
    random_state=RANDOM_STATE
)

for fold_idx, (train_index, val_index) in enumerate(
    skf.split(df, df["label"])
):
    fold_dir = os.path.join(OUTPUT_BASE_DIR, str(fold_idx))
    os.makedirs(fold_dir, exist_ok=True)

    train_df = df.iloc[train_index]
    val_df = df.iloc[val_index]

    # Save
    train_path = os.path.join(fold_dir, "train.tsv")
    val_path = os.path.join(fold_dir, "validation.tsv")

    train_df.to_csv(train_path, sep='\t', index=False, encoding='utf-8')
    val_df.to_csv(val_path, sep='\t', index=False, encoding='utf-8')

    print(f"Fold {fold_idx}")
    print(f"  Train size: {len(train_df)}")
    print(f"  Validation size: {len(val_df)}")
    print(f"  Saved to: {fold_dir}")
    print("-" * 40)

print("5-fold stratified split completed.")