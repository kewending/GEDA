from transformers import BertTokenizer
import torch
from utils import get_dataset_from_file, save_results_to_tsv, train_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = 'bert-base-uncased'
DATASET_DIR = 'datasets'
AUGMENT_DIR = f'aug_datasets'
RESULT_DIR = "results"
DATASET = "adress"
TEMP_DIR = "temp/"
METHODS = ["eda", "cbert", "ladam", "ssmba"]
low = "25"
RANGE = 15
NUM_AUG = 32

def main():

    # Load the tokenizer
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    max_length = 512

    test_file = f"{DATASET_DIR}/{DATASET}/test.tsv"

    for method in METHODS:
        result_file = f"{RESULT_DIR}/{DATASET}/{method}-{NUM_AUG}.tsv"
        final_results = {"final": []}

        for seed in range(RANGE):
            train_file = f"{AUGMENT_DIR}/{DATASET}/{method}/{low}/{seed}/{NUM_AUG}/train.tsv"
            val_file = f"{DATASET_DIR}/{DATASET}/{seed}/validation.tsv"
            tokenized_dataset, num_labels = get_dataset_from_file(train_file, val_file, test_file, tokenizer, max_length)

            train_length = len(tokenized_dataset["train"])
            epochs = 2 if train_length >= 1000 else 3 if train_length >= 500 else 5 if train_length >= 200 else 8

            val_result, test_metrics = train_model(MODEL_NAME, tokenized_dataset, num_labels, tokenizer, temp = f"{TEMP_DIR}-{seed}", num_train_epochs=epochs)
            final_results["final"].append(test_metrics)
            indiviual = {"val": val_result, "test": test_metrics}
            save_results_to_tsv(indiviual, f"{seed}-{method}", result_file)
        save_results_to_tsv(final_results, f"{method}-{NUM_AUG}", result_file)
    
if __name__ == "__main__":
    main()