import os
import pandas as pd
from tqdm import tqdm
from datasets import Dataset
from geda import Augmenter
from transformers import AutoTokenizer
from utils import aug_preprocess_function

def gen_geda(input_file, output_file, model_path, alpha_r, alpha_i, alpha_s, alpha_d, num_aug, r_high, i_high, s_high, d_high):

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
    augmenter = Augmenter(model_name=model_path, alpha_r=alpha_r, alpha_i=alpha_i, alpha_s=alpha_s, alpha_d=alpha_d, num_aug=num_aug, r_high=r_high, i_high=i_high, s_high = s_high, d_high=d_high)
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

if __name__ == "__main__":
    DATASET_DIR = f'datasets'
    AUGMENT_DIR = f'aug_datasets'
    MODEL_DIR = f'models'
    NUM_AUG = 32
    LOW_REGIME = 25
    MODEL_NAME = 'bert-base-uncased'
    RESULT_DIR = f"results"
    METHOD = "geda"
    TEMP_DIR = "temp/"
    RANGE = 15
    DATASET = "sst2"

    for seed in range(RANGE):
        input_file = f"{DATASET_DIR}/{DATASET}/{LOW_REGIME}/{seed}/train.tsv" if LOW_REGIME else f"{DATASET_DIR}/{DATASET}/{seed}/train.tsv"
        output_file = f"{AUGMENT_DIR}/{DATASET}/{METHOD}/{LOW_REGIME}/{seed}/{NUM_AUG}/train.tsv"
        model_path = f"{MODEL_DIR}/cbert/{DATASET}_{LOW_REGIME}_{seed}"

        gen_geda(input_file, output_file, model_path, alpha_r=0.15, alpha_i=0.15, alpha_s=0.15, alpha_d=0.15, num_aug=NUM_AUG, r_high=40, i_high=40, s_high = 20, d_high=20)