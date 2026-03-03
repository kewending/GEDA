from ssmba_new import gen_neighborhood
import argparse
import warnings
from transformers import logging
warnings.filterwarnings("ignore", message=".*generative capabilities.*")
warnings.filterwarnings("ignore", message=".*were not used when initializing.*")
warnings.filterwarnings("ignore", message=".*1Torch was not compiled with flash attention.*")
logging.set_verbosity_error()

DATASET_DIR = f'datasets'
AUGMENT_DIR = f'aug_datasets'
DATASETS = ["sst2", "sst5", "subj", "rt", "imdb", "trec"]
NUM_AUG = [32]
LOW_REGIME = [10, 25, 50]
METHOD = "ssmba"
RANGE = 5

if __name__ == "__main__":

    for low in LOW_REGIME:
        for num in NUM_AUG:
            for dataset in DATASETS:
                input_files = []
                output_files = []
                for seed in range(RANGE):
                    input_path = f"../../{DATASET_DIR}/{dataset}/{low}/{seed}/train.tsv" if low else f"../../{DATASET_DIR}/{dataset}/{seed}/train.tsv"
                    input_files.append(input_path)
                    output_file = f"../../{AUGMENT_DIR}/{dataset}/{METHOD}/{low}/{seed}/{num}/train.tsv"
                    output_files.append(output_file)

                # Create args object
                args = argparse.Namespace(
                    input_files=input_files,
                    output_files=output_files,
                    text_column="text",
                    label_column="label", 
                    context_column=None,
                    include_original=True,
                    model="bert-base-uncased",
                    tokenizer="bert-base-uncased",
                    num_samples=num,
                    noise_prob=0.15,
                    random_token_prob=0.1,
                    leave_unmasked_prob=0.1,
                    batch=4,
                    max_tries=10,
                    min_len=4,
                    max_len=512,
                    topk=-1,
                    seed=42,
                    shard=0,
                    num_shards=1
                )

                # Run augmentation
                gen_neighborhood(args)
