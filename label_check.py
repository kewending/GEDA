from transformers import AutoTokenizer, BertForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding
import torch
from utils import compute_metrics, get_dataset_from_file
def model(model_name, tokenized_dataset, num_labels, tokenizer):

    # Initialize the model. num_labels corresponds to the number of classes.
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Define training arguments
    training_args = TrainingArguments(
        output_dir="temp/",
        eval_strategy = "epoch" ,
        save_strategy = "epoch" , 
        learning_rate = 4e-5, 
        num_train_epochs=3,             
        per_device_train_batch_size=16,   
        per_device_eval_batch_size=16,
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

    test_metrics = trainer.evaluate(tokenized_dataset["test"])
    print(f"Test Accuracy: {test_metrics['eval_accuracy']:.4f} | F1: {test_metrics['eval_f1']:.4f} | Precision: {test_metrics['eval_precision']:.4f} | Recall: {test_metrics['eval_recall']:.4f}")

    return test_metrics

# Load the full trained classifier
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = 'bert-base-uncased'
DATASET_DIR = f'aug_datasets'
RESULT_DIR = f"results"
MODEL_DIR = f"models/classifier"
METHOD = "geda"
DATASETS = ["sst2", "subj", "rt", "imdb", "sst5", "trec"]

def main():
    max_length = 512

    for dataset in DATASETS:
        test_file = f"{DATASET_DIR}/{dataset}/{METHOD}/25/0/32/train.tsv"
        if dataset == "imdb":
            max_length = 512
        else:
            max_length = 128
            
        model_name = f"{MODEL_DIR}/{dataset}"
        # Load the tokenizer
        tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
            
        train_file = test_file 
        val_file = test_file 
        tokenized_dataset, num_labels = get_dataset_from_file(train_file, val_file, test_file, tokenizer, max_length)

        model(model_name, tokenized_dataset, num_labels, tokenizer)
if __name__ == "__main__":
    main()