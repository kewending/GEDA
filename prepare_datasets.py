import os
import re
import io
import tarfile
import requests
import pandas as pd
from datasets import load_dataset, concatenate_datasets, Dataset
from sklearn.model_selection import train_test_split

# --- Configuration ---
DATASET_DIR = 'datasets'
RT_URL = "https://www.cs.cornell.edu/people/pabo/movie-review-data/rt-polaritydata.tar.gz"
TRAIN_SAMPLE_SIZES = [10, 25, 50]
VALIDATION_SAMPLE_SIZE = 10
NUM_SEEDS = 15
RANDOM_SEED = 42

# --- Helper Functions ---

def download_and_extract_rt(url):
    print(f"Downloading RT dataset from {url}...")
    response = requests.get(url)
    response.raise_for_status()
    
    data = []
    with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as tar:
        mapping = {
            "rt-polaritydata/rt-polarity.pos": (1, "positive"),
            "rt-polaritydata/rt-polarity.neg": (0, "negative")
        }
        
        for internal_path, (label_id, label_text) in mapping.items():
            member = tar.getmember(internal_path)
            f = tar.extractfile(member)
            if f:
                content_stream = io.TextIOWrapper(f, encoding='latin-1')
                lines = content_stream.readlines()
                
                for line in lines:
                    clean_line = line.strip()
                    if clean_line:  # Avoid empty lines at the end of the file
                        data.append({
                            "text": clean_line, 
                            "label": label_id, 
                            "label_text": label_text
                        })
    return data

def clean_texts(texts):
    """Clean text by removing HTML, normalizing whitespace and punctuation."""
    replacements = {
        "-lrb-": "(", "-rrb-": ")", "-lsb-": "[", "-rsb-": "]",
        "-lcb-": "{", "-rcb-": "}", "\\/": "", "``": "", "''": ""
    }

    def _clean_single(text: str) -> str:
        for old, new in replacements.items():
            text = text.replace(old, new)
        text = text.lower()
        text = re.sub(r"<.*?>", " ", text) # Remove HTML
        text = re.sub(r"[^a-z\s,\.\"\'\-\!\?]", " ", text) # Filter chars
        
        # Collapse repeated punctuation
        for char in ".-!?":
            text = re.sub(f"\\{char}{{2,}}", char, text)
            
        return re.sub(r"\s+", " ", text).strip()

    if isinstance(texts, str):
        return _clean_single(texts)
    return [_clean_single(t) for t in texts]

def save_dataset_to_file(dataset: Dataset, path):
    """Saves a dataset into Stratified Train/Val/Test TSV files."""
    os.makedirs(path, exist_ok=True)
    df = dataset.to_pandas()

    # 80/10/10 Split
    train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=RANDOM_SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["label"], random_state=RANDOM_SEED)

    train_df.to_csv(f"{path}/train.tsv", sep="\t", index=False, encoding='utf-8')
    val_df.to_csv(f"{path}/validation.tsv", sep="\t", index=False, encoding='utf-8')
    test_df.to_csv(f"{path}/test.tsv", sep="\t", index=False, encoding='utf-8')

def sample_tsv_low_data_regime(train_file_path, output_folder_path, train_size, val_size, seed):
    """
    Sample a TSV file to create train and validation sets for low data regime simulation.
    
    Parameters:
    - train_file_path (str): Path to the input train.tsv file
    - output_folder_path (str): Path to the output folder to save output tsv
    - train_sample_size (int): Number of samples per label for training set
    - val_size (int): Number of samples per label for validation set
    - seed (int): Random seed for reproducibility
    """
    os.makedirs(output_folder_path, exist_ok=True)
    
    # Load Main Train
    df = pd.read_csv(train_file_path, sep='\t', encoding='utf-8')
    
    # If size >= 80, supplement with validation.tsv to ensure enough per-class samples
    if train_size >= 80:
        val_path = os.path.join(os.path.dirname(train_file_path), "validation.tsv")
        if os.path.exists(val_path):
            v_df = pd.read_csv(val_path, sep='\t', encoding='utf-8')
            df = pd.concat([df, v_df], ignore_index=True)

    train_samples, val_samples = [], []
    
    for label, group in df.groupby("label"):
        shuffled = group.sample(frac=1, random_state=seed).reset_index(drop=True)
        train_samples.append(shuffled.iloc[:train_size])
        val_samples.append(shuffled.iloc[train_size : train_size + val_size])
    
    # Combine and save
    final_train = pd.concat(train_samples).sample(frac=1, random_state=seed).reset_index(drop=True)
    final_val = pd.concat(val_samples).sample(frac=1, random_state=seed).reset_index(drop=True)
    
    final_train.to_csv(f'{output_folder_path}/train.tsv', sep='\t', index=False, encoding='utf-8')
    final_val.to_csv(f'{output_folder_path}/validation.tsv', sep='\t', index=False, encoding='utf-8')

# --- Main Execution ---

if __name__ == "__main__":
    # 1. Process Standard HuggingFace Datasets
    hf_configs = {
        "sst5": "SetFit/sst5",
        "sst2": "SetFit/sst2",
        "subj": "SetFit/subj",
        "imdb": "SetFit/imdb",
        "trec": "SetFit/TREC-QC"
    }

    for name, path in hf_configs.items():
        print(f"Processing {name}...")
        ds = load_dataset(path)
        full_ds = concatenate_datasets(list(ds.values()))
        
        if name == "trec":
            full_ds = full_ds.remove_columns(['label', 'label_text', 'label_original', 'label_coarse_original']).rename_column('label_coarse', 'label').rename_column('label_coarse_text', 'label_text')
        
        full_ds = full_ds.map(lambda x: {"text": clean_texts(x["text"])}, batched=True)
        save_dataset_to_file(full_ds, f"{DATASET_DIR}/{name}")

    # 2. Process RT Polarity (Manual Download)
    rt_data = download_and_extract_rt(RT_URL)
    full_rt = Dataset.from_pandas(pd.DataFrame(rt_data))
    full_rt = full_rt.map(lambda x: {"text": clean_texts(x["text"])}, batched=True)
    save_dataset_to_file(full_rt, f"{DATASET_DIR}/rt")

    # 3. Generate Low Data Regime Splits
    print("Generating Low Data Regime Splits...")
    for dataset_name in ["sst5", "sst2", "subj", "trec", "imdb", "rt"]:
        base_train = f"{DATASET_DIR}/{dataset_name}/train.tsv"
        for size in TRAIN_SAMPLE_SIZES:
            for seed in range(NUM_SEEDS):
                out_dir = f"{DATASET_DIR}/{dataset_name}/{size}/{seed}"
                sample_tsv_low_data_regime(base_train, out_dir, size, VALIDATION_SAMPLE_SIZE, seed)

    print("All datasets processed and organized!")