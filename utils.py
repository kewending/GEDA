import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
import os
import csv
from typing import Dict
import pandas as pd
from datasets import Dataset, DatasetDict

from transformers import BertForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding
import shutil

# Function to compute metrics
def compute_metrics(eval_pred):
    """Compute metrics for evaluation"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted', zero_division=0)
    accuracy = accuracy_score(labels, predictions)
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

# Tokenize the dataset
def preprocess_function(examples, tokenizer, max_length):

    labels = torch.tensor(examples["label"])
    encodings = tokenizer(
        examples["text"],
        padding='max_length',
        max_length=max_length,
        truncation=True,
        return_tensors='pt'
    )
    
    return {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "labels": labels
    }

# Tokenize the dataset for CBERT
def aug_preprocess_function(examples, tokenizer):
    labels  = torch.tensor(examples["label"], dtype=torch.long)
    # Tokenize the entire batch at once
    encoding = tokenizer(
        examples["text"],
        padding="longest",
        truncation=True,
        return_tensors='pt'
    )
    length = len(encoding["attention_mask"])

    # Vectorized token_type_ids: set positions where attention_mask == 1 to label
    # attention_mask shape: [batch_size, seq_len]
    token_type_ids = encoding["attention_mask"].clone()
    # Expand labels to match the sequence length
    expanded_labels = labels.unsqueeze(1).expand(-1, length)
    token_type_ids = torch.where(encoding["attention_mask"] == 1, expanded_labels, token_type_ids)

    return {
        "input_ids": encoding["input_ids"],
        "token_type_ids": token_type_ids,
        "attention_mask": encoding["attention_mask"],
        "labels": labels
    }

def get_dataset_from_file(train_file, val_file, test_file, tokenizer, max_length):
    print(f"Training: {train_file}")
    train_df = pd.read_csv(train_file, sep="\t", encoding='utf-8')
    val_df = pd.read_csv(val_file, sep="\t", encoding='utf-8')
    test_df = pd.read_csv(test_file, sep="\t", encoding='utf-8')
    labels = train_df["label"].astype(int).tolist()
    print(f"Train: {len(train_df)} Val: {len(val_df)} Test: {len(test_df)}")

    dataset = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "val": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    tokenized_dataset = dataset.map(
        lambda examples: preprocess_function(examples, tokenizer=tokenizer, max_length=max_length),
        batched=True
    )
    tokenized_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    return tokenized_dataset, len(set(labels))

def save_results_to_tsv(results: Dict, experiment_name: str, output_file: str = 'results.tsv'):
    # Create folder if it doesn't exist
    if os.path.dirname(output_file):
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Flatten the results into a single dictionary (one row)
    row = {"experiment": experiment_name}
    
    # Add Val/Test metrics with prefixes
    for split in ["val", "test"]:
        if results.get(split):
            for metric, value in results[split].items():
                row[f"{split}_{metric}"] = round(value, 4)
    
    # Process "Final" results (averages and std)
    if results.get("final"):
        final_data = results["final"]
        keys = final_data[0].keys()
        for key in keys:
            vals = [res[key] for res in final_data]
            row[f"final_avg_{key}"] = round(np.mean(vals), 4)
            row[f"final_std_{key}"] = round(np.std(vals), 4)

    # Determine if we need to write the header
    file_exists = os.path.isfile(output_file)
    
    with open(output_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=row.keys(), delimiter='\t')
        
        if not file_exists:
            writer.writeheader()
        
        writer.writerow(row)

def save_results_to_txt(results: Dict, output_file: str = 'experiment_results.txt'):
    """
    Save experiment results to a formatted text file
    
    Args:
        results: Dictionary containing experiment results from run_multiple_splits_experiment
        output_file: Path to output text file
    """
    # Create folder if it does not exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'a') as f:
        if results.get("val") is not None:
            val_result = results["val"]
            f.write("Validation Results:\n")
            for key, value in val_result.items():
                f.write(f"{key}: {value:.2f}\t")
            f.write("\n" + "-" * 30 + "\n")

        if results.get("test") is not None:
            test_result = results["test"]
            f.write("Test Results:\n")
            for key, value in test_result.items():
                f.write(f"{key}: {value:.2f}\t")
            f.write("\n" + "-" * 30 + "\n")
        
        if results.get("final") is not None:
            final_result = results["final"]
            avg_test_results = {key: np.mean([res[key] for res in final_result]) for key in final_result[0].keys()}
            std_test_results = {key: np.std([res[key] for res in final_result]) for key in final_result[0].keys()}
            f.write("Final Results:\n")
            for key, value in avg_test_results.items():
                f.write(f"{key}: {value:.2f}\t")
            f.write("\n" + "-" * 30 + "\n")
            for key, value in std_test_results.items():
                f.write(f"{key}: {value:.2f}\t")
            f.write("\n" + "-" * 30 + "\n")

def train_model(model_name, tokenized_dataset, num_labels, tokenizer, num_train_epochs=8, temp="temp/", batch_size=4, save_path=None):

    # Initialize the model. num_labels corresponds to the number of classes.
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Define training arguments
    training_args = TrainingArguments(
        output_dir=temp,
        eval_strategy = "epoch" ,
        save_strategy = "epoch" , 
        learning_rate = 4e-5, 
        num_train_epochs=num_train_epochs,             
        per_device_train_batch_size=batch_size,   
        per_device_eval_batch_size=batch_size,
        warmup_steps=100,                
        logging_steps=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        report_to="none"
    )

    # Create the Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"].shuffle(seed=1),
        eval_dataset=tokenized_dataset["val"],
        compute_metrics=compute_metrics,
        data_collator=data_collator,
    )

    # Train the model
    trainer.train()

    val_metrics = trainer.evaluate(tokenized_dataset["val"])
    print_metrics(val_metrics)

    # Evaluate the model on the test set
    test_metrics = trainer.evaluate(tokenized_dataset["test"])
    print_metrics(test_metrics)

    if save_path:
        print(f"Model saved at: {save_path}")
        trainer.save_model(f"{save_path}")

    shutil.rmtree(temp)
    return val_metrics, test_metrics

def print_metrics(metrics):
    msg = ""
    for key, value in metrics.items():
        msg += f"{key}: {value:.4f} |"
    print(msg)