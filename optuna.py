from geda import Augmenter
import os
from tqdm import tqdm
import optuna
from transformers import AutoTokenizer
from datasets import Dataset
import numpy as np
import pandas as pd
from utils import train_model, aug_preprocess_function, get_dataset_from_file, save_results_to_tsv

DATASET_DIR = f'datasets'
AUGMENT_DIR = f'aug_datasets'
MODEL_DIR = f'models'
NUM_AUG = 32
MODEL_NAME = 'bert-base-uncased'
RESULT_DIR = f"results"
METHOD = "geda"
TEMP_DIR = "temp/"
RANGE = 15
DATASETS = ["sst2" , "rt", "imdb", "sst5", "subj", "trec"]
DATASET = "adress"
LOW = 25

# Generate augmented sentences
def gen_geda(input_file, output_file, model_path, alpha_r, alpha_i, alpha_s, alpha_d, num_aug, r_high, r_low, i_high, i_low, s_high, s_low, d_high, d_low):

    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Load data
    df = pd.read_csv(input_file, sep='\t', encoding='utf-8')
    
    # Validate columns
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError("Input file must contain 'text' and 'label' columns")
    
    # Initialize augmenter
    augmenter = Augmenter(model_name=model_path, alpha_r=alpha_r, alpha_i=alpha_i, alpha_s=alpha_s, alpha_d=alpha_d, num_aug=num_aug, r_high=r_high, r_low=r_low, i_high=i_high, i_low=i_low, s_high = s_high, s_low=s_low, d_high=d_high, d_low=d_low)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    hf_dataset = Dataset.from_pandas(df)

    tokenized_dataset = hf_dataset.map(
        lambda examples: aug_preprocess_function(examples, tokenizer=tokenizer),
        batched=True,
        batch_size=1,
        remove_columns=hf_dataset.column_names,
        load_from_cache_file=True  
    )

    tokenized_dataset.set_format("torch", columns=["input_ids", "attention_mask", "token_type_ids", "labels"])

    aug_labels = []
    aug_texts = []
    aug_types = []
    for data in tqdm(tokenized_dataset, desc="Augmenting"):

        augmented_texts = augmenter.Attention_EDA(input_ids=data["input_ids"], attention_mask=data["attention_mask"], token_type_ids=data["token_type_ids"])
        text_size = len(augmented_texts)
        aug_type, augmented_text = zip(*augmented_texts)
        aug_label = [data['labels'].item()] * text_size
        aug_texts.extend(augmented_text)
        aug_labels.extend(aug_label)
        aug_types.extend(aug_type)
    
    aug_df = pd.DataFrame({
        "type":aug_types,
        "text": aug_texts,
        "label":aug_labels
    })

    aug_df.to_csv(output_file, sep="\t", index=False)

    print(f"Generated augmented sentences from {input_file} to {output_file} with num_aug={num_aug} total={len(aug_df)}")

# 1. Define an objective function to be maximized.
def objective(trial):

    # Suggest values of the hyperparameters using a trial object.
    t_r_high = trial.suggest_int('r_high', 0, 100)
    t_i_high = trial.suggest_int('i_high', 0, 100)
    t_s_high = trial.suggest_int('s_high', 0, 100)
    t_d_high = trial.suggest_int('d_high', 0, 100)

    train_name = f"RISD_{t_r_high}_{t_i_high}_{t_s_high}_{t_d_high}"

    for seed in range(RANGE):
        input_file = f"{DATASET_DIR}/{DATASET}/{LOW}/{seed}/train.tsv"
        output_file = f"{AUGMENT_DIR}/{DATASET}/{METHOD}/{LOW}/{seed}/{NUM_AUG}/train_{train_name}.tsv"
        model_path = f"{MODEL_DIR}/cbert/{DATASET}_{LOW}_{seed}"

        gen_geda(input_file, output_file, model_path, alpha_r=0.15, alpha_i=0.15, alpha_s=0.15, alpha_d=0.15, num_aug=NUM_AUG, r_high=t_r_high, r_low=0, i_high=t_i_high, i_low=0, s_high = t_s_high, s_low=0, d_high=t_d_high, d_low=0)
    
    # 3. Train the model on aug data
    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    max_length = 512

    test_file = f"{DATASET_DIR}/{DATASET}/test.tsv"
    result_file = f"{RESULT_DIR}/{DATASET}/{METHOD}_{NUM_AUG}_{train_name}.tsv"
    final_val_results = {"final": []}
    final_test_results = {"final": []}
    for seed in range(RANGE):
        train_file = f"{AUGMENT_DIR}/{DATASET}/{METHOD}/{seed}/{NUM_AUG}/train_{train_name}.tsv"
        val_file = f"{DATASET_DIR}/{DATASET}/{seed}/validation.tsv"
        tokenized_dataset, num_labels = get_dataset_from_file(train_file, val_file, test_file, tokenizer, max_length)

        val_result, test_metrics = train_model(MODEL_NAME, tokenized_dataset, num_labels, tokenizer, temp = f"{TEMP_DIR}_{train_name}_{seed}", num_train_epochs=3)
        final_val_results["final"].append(val_result)
        final_test_results["final"].append(test_metrics)
        indiviual = {"val": val_result, "test": test_metrics}
        save_results_to_tsv(indiviual, seed, result_file)
    save_results_to_tsv(final_val_results, "val", result_file)
    save_results_to_tsv(final_test_results, "test", result_file)

    avg_val_results = {key: np.mean([res[key] for res in final_val_results["final"]]) for key in final_val_results["final"][0].keys()}
    return avg_val_results["eval_accuracy"]

def main():
    print(f"\n{'='*20}")
    print(f"Starting Study for Dataset: {DATASET}")
    print(f"{'='*20}\n")

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=100)

    study_summary = f"{RESULT_DIR}/{DATASET}/{METHOD}_{NUM_AUG}_risd_summary.txt"

    with open(study_summary, "w") as f:
        f.write(f"Best Trial: {study.best_trial.number}\n")
        f.write(f"Best Value: {study.best_value}\n")
        f.write("-" * 30 + "\n")
        
        for trial in study.trials:
            f.write(f"Trial {trial.number}: Value {trial.value}, Params: {trial.params}\n")

if __name__ == "__main__":
    for current_dataset in DATASETS:
        DATASET = current_dataset
        main()