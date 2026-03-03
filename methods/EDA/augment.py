# Easy data augmentation techniques for text classification
# Jason Wei and Kai Zou
# Update to work with tsv file with "text", "label", and "label_text" as column

from eda import *
import argparse
import csv
from os.path import dirname, basename, join
import os

# Arguments to be parsed from command line
ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True, type=str, help="input file of unaugmented data")
ap.add_argument("--output", required=False, type=str, help="output file of augmented data")
ap.add_argument("--num_aug", required=False, type=int, help="number of augmented sentences per original sentence")
ap.add_argument("--alpha_sr", required=False, type=float, help="percent of words in each sentence to be replaced by synonyms")
ap.add_argument("--alpha_ri", required=False, type=float, help="percent of words in each sentence to be inserted")
ap.add_argument("--alpha_rs", required=False, type=float, help="percent of words in each sentence to be swapped")
ap.add_argument("--alpha_rd", required=False, type=float, help="percent of words in each sentence to be deleted")
args = ap.parse_args()

# Output file
output = args.output if args.output else join(dirname(args.input), 'eda_' + basename(args.input))

# Number of augmented sentences per original sentence
num_aug = args.num_aug if args.num_aug else 9

# Augmentation parameters
alpha_sr = args.alpha_sr if args.alpha_sr is not None else 0.1
alpha_ri = args.alpha_ri if args.alpha_ri is not None else 0.1
alpha_rs = args.alpha_rs if args.alpha_rs is not None else 0.1
alpha_rd = args.alpha_rd if args.alpha_rd is not None else 0.1

if alpha_sr == alpha_ri == alpha_rs == alpha_rd == 0:
     ap.error('At least one alpha should be greater than zero')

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

# Main function
if __name__ == "__main__":
    gen_eda(args.input, output, alpha_sr, alpha_ri, alpha_rs, alpha_rd, num_aug)