from transformers import BertTokenizer
import torch
from utils import save_results_to_tsv, get_dataset_from_file, train_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = 'bert-base-uncased'
DATASET_DIR = f'datasets'
RESULT_DIR = f"results"
DATASETS = ["sst2", "sst5", "subj", "rt", "imdb", "trec"]
MODEL_DIR = f"models/classifier"
TEMP_DIR = f"temp"

def main():
    # Load the tokenizer
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    max_length = 512

    for dataset in DATASETS:
        if dataset == "imdb":
            max_length = 512
        else:
            max_length = 128
    
        train_file = f"{DATASET_DIR}/{dataset}/train.tsv"
        val_file = f"{DATASET_DIR}/{dataset}/validation.tsv"
        test_file = f"{DATASET_DIR}/{dataset}/test.tsv"

        result_file = f"{RESULT_DIR}/{dataset}/full_classifier.tsv"
        output_dic = f"{MODEL_DIR}/{dataset}"
        temp_path = f"{TEMP_DIR}/{dataset}_full_classifier"

        tokenized_dataset, num_labels = get_dataset_from_file(train_file, val_file, test_file, tokenizer, max_length)
        val_result, test_metrics = train_model(MODEL_NAME, tokenized_dataset, num_labels, tokenizer, num_train_epochs=5, temp=temp_path, batch_size=16, save_path=output_dic)

        indiviual = {"val": val_result, "test": test_metrics}
        save_results_to_tsv(indiviual, "full_classifier", result_file)
if __name__ == "__main__":
    main()