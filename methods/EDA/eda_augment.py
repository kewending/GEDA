# Update to work with tsv file with "text", "label", and "label_text" as column
from eda import *
import csv
import os

# Generate augmented sentences
def gen_eda(input_file, output_file, alpha_sr, alpha_ri, alpha_rs, alpha_rd, num_aug=9):
    # Create folder if it does not exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(input_file, 'r', newline='', encoding='utf-8') as fin, \
         open(output_file, 'w', newline='', encoding='utf-8') as fout:

        reader = csv.DictReader(fin, delimiter='\t')
        fieldnames = ['text', 'label', 'label_text']
        writer = csv.DictWriter(fout, fieldnames=fieldnames, delimiter='\t')
        writer.writeheader()

        for i, row in enumerate(reader):
            text = row['text']
            label = row['label']
            label_text = row['label_text']

            # Generate augmented sentences
            aug_sentences = eda(text, alpha_sr=alpha_sr, alpha_ri=alpha_ri, alpha_rs=alpha_rs, p_rd=alpha_rd, num_aug=num_aug)
            
            # Write augmented sentences
            for aug_text in aug_sentences:
                writer.writerow({'text': aug_text, 'label': label, 'label_text': label_text})

    print(f"Generated augmented sentences from {input_file} to {output_file} with num_aug={num_aug}")

DATASET_DIR = f'datasets'
AUGMENT_DIR = f'aug_datasets'
DATASETS = ["sst2", "sst5", "subj", "rt", "imdb", "trec"]
NUM_AUG = [32]
LOW_REGIME = [10, 25, 50]
RANGE = 15

if __name__ == "__main__":
    for dataset in DATASETS:
        for low in LOW_REGIME:
            for num in NUM_AUG:
                for seed in range(RANGE):
                    input_path = f"../../{DATASET_DIR}/{dataset}/{low}/{seed}/train.tsv" if low else f"../../{DATASET_DIR}/{dataset}/{seed}/train.tsv"
                    output_file = f"../../{AUGMENT_DIR}/{dataset}/eda/{low}/{seed}/{num}/train.tsv"
                    gen_eda(input_path, output_file, alpha_sr=0.15, alpha_ri=0.15, alpha_rs=0.15, alpha_rd=0.15, num_aug=num)
