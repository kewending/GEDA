# Wrap LADAM into a class and fix list index out of range error

import torch
import random
import pandas as pd
import numpy as np
import re
from transformers import BertTokenizer, BertModel
from typing import Tuple, List
import logging
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LADAMDataAugmenter:
    def __init__(self, model_name: str = "bert-base-uncased", max_length: int = 256):
        """
        Initialize LADAM Data Augmenter
        
        Args:
            model_name: BERT model name
            max_length: Maximum token length for each sentence (should be ~256 for pair processing)
        """
        self.max_length = max_length
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        logger.info(f"Model loaded on device: {self.device}")
    
    def clean_text(self, line: str) -> str:
        """Clean and normalize text"""
        clean_line = ""

        line = line.replace("’", "")
        line = line.replace("'", "")
        line = line.replace("-", " ")
        line = line.replace("\t", " ")
        line = line.replace("\n", " ")
        line = line.lower()

        for char in line:
            if char in 'qwertyuiopasdfghjklzxcvbnm ':
                clean_line += char
            else:
                clean_line += ' '

        clean_line = re.sub(' +', ' ', clean_line)
        if clean_line[0] == ' ':
            clean_line = clean_line[1:]
        return clean_line
    
    def truncate_text(self, text: str) -> str:
        """Truncate text to fit within max_length tokens"""
        tokens = self.tokenizer.tokenize(text)
        if len(tokens) > self.max_length - 2:  # Account for [CLS] and [SEP]
            tokens = tokens[:self.max_length - 2]
            text = self.tokenizer.convert_tokens_to_string(tokens)
        return text
    
    def calculate_attention_and_replace(self, sentence1: str, sentence2: str) -> str:
        """
        Calculate attention scores between two sentences and replace a word
        
        Args:
            sentence1: Source sentence to be modified
            sentence2: Reference sentence for word replacement
            
        Returns:
            Modified sentence1 with word replacement based on attention scores
        """
        # Clean and truncate sentences
        sentence1 = self.truncate_text(self.clean_text(sentence1))
        sentence2 = self.truncate_text(self.clean_text(sentence2))
        
        # Tokenize and get model inputs
        inputs = self.tokenizer(
            sentence1, sentence2, 
            return_tensors='pt', 
            padding=True, 
            truncation=True, 
            max_length=512  # Total length for the pair
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get attention scores
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=True)
        
        attentions = outputs.attentions[0][0]  # First layer, first head
        attention_scores = attentions.detach().cpu().numpy()

        tokens1 = self.tokenizer.tokenize(sentence1)
        tokens2 = self.tokenizer.tokenize(sentence2)

        # Calculate offsets for slicing
        # Sentence 1 starts after [CLS] (index 0), so index 1 to len+1
        s1_end = len(tokens1) + 1 
        # Sentence 2 starts after Sentence 1's [SEP]
        s2_start = s1_end + 1
        s2_end = s2_start + len(tokens2)

        # Slice: Rows = Sentence 1 tokens, Cols = Sentence 2 tokens
        # mean across all attention heads
        cross_attn = attention_scores[:, 1:s1_end, s2_start:s2_end].mean(axis=0)

        # Pick a random token index from Sentence 1
        rand_idx1 = np.random.choice(len(tokens1))
        
        # Find the token in Sentence 2 that Sentence 1's token attends to most
        best_idx2 = np.argmax(cross_attn[rand_idx1])
        
        # Replace only that specific token
        replacement_token = tokens2[best_idx2]
        tokens1[rand_idx1] = replacement_token
        
        # Convert tokens back to a readable string
        new_sentence = self.tokenizer.convert_tokens_to_string(tokens1)

        return new_sentence
    
    def augment_dataset(self, df: pd.DataFrame, n_augmentations: int = 1) -> pd.DataFrame:
        """
        Augment the entire dataset
        
        Args:
            df: DataFrame with 'text' and 'label' columns
            n_augmentations: Number of augmentation rounds
            
        Returns:
            DataFrame with original + augmented data
        """
        original_data = df.copy()
        augmented_data = []
        
        for aug_round in range(n_augmentations):
            logger.info(f"Starting augmentation round {aug_round + 1}/{n_augmentations}")
            
            for i, row in df.iterrows():
                
                text = row['text']
                label = row['label']
                label_text = row['label_text']
                
                # Skip empty or very short texts
                if len(text) < 2:
                    print(f"Row {i}: Text too short")
                    logger.warning(f"Row {i}: Text too short")
                    continue
                
                # Find a random sentence with the same label
                same_label_mask = (df['label'] == label) & (df.index != i)
                same_label_indices = df[same_label_mask].index.tolist()
                
                random_idx = random.choice(same_label_indices)
                reference_text = str(df.loc[random_idx, 'text']).strip()
                
                # Generate augmented text
                augmented_text = self.calculate_attention_and_replace(text, reference_text)
                
                # Only add if the augmented text is different 
                if (augmented_text != self.clean_text(text)):
                    augmented_data.append({
                        'text': augmented_text,
                        'label': label,
                        'label_text': label_text
                    })
                else:
                    logger.warning(f"Row {i}: No valid augmentation generated")
        
        # Combine original and augmented data
        if augmented_data:
            augmented_df = pd.DataFrame(augmented_data)
            result_df = pd.concat([original_data, augmented_df], ignore_index=True)
        else:
            logger.warning("No augmented data generated!")
            result_df = original_data
        
        logger.info(f"Original samples: {len(original_data)}, Augmented samples: {len(augmented_data)}")
        return result_df

def process_single_file(input_file: str, output_file: str, n_augmentations: int = 1, max_length: int = 256, model_name: str = "bert-base-uncased") -> bool:
    """
    Process a single input file and generate augmented output
    
    Args:
        input_file: Path to input TSV file
        output_file: Path to output TSV file
        n_augmentations: Number of augmentation rounds
        max_length: Maximum token length per sentence
        model_name: BERT model name
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}")

        # Load data
        logger.info(f"Loading data from {input_file}")
        df = pd.read_csv(input_file, sep='\t', encoding='utf-8')
        
        # Validate columns
        if 'text' not in df.columns or 'label' not in df.columns:
            raise ValueError("Input file must contain 'text' and 'label' columns")
        
        logger.info(f"Loaded {len(df)} samples from {input_file}")
        
        # Initialize augmenter
        augmenter = LADAMDataAugmenter(model_name=model_name, max_length=max_length)
        
        # Perform augmentation
        augmented_df = augmenter.augment_dataset(df, n_augmentations)
        
        # Save results
        augmented_df.to_csv(output_file, sep='\t', index=False, encoding='utf-8')
        logger.info(f"Saved {len(augmented_df)} samples to {output_file}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error processing {input_file}: {e}")
        return False

def process_multiple_files(file_pairs: List[Tuple[str, str]], n_augmentations: int = 1,max_length: int = 256, model_name: str = "bert-base-uncased") -> None:
    """
    Process multiple input/output file pairs
    
    Args:
        file_pairs: List of (input_file, output_file) tuples
        n_augmentations: Number of augmentation rounds
        max_length: Maximum token length per sentence
        model_name: BERT model name
    """
    successful = 0
    failed = 0
    
    logger.info(f"Processing {len(file_pairs)} file pairs")
    
    for i, (input_file, output_file) in enumerate(file_pairs, 1):
        logger.info(f"Processing file pair {i}/{len(file_pairs)}: {input_file} -> {output_file}")
        
        success = process_single_file(
            input_file, output_file, n_augmentations, max_length, model_name
        )
        
        if success:
            successful += 1
        else:
            failed += 1
    
    logger.info(f"Processing complete: {successful} successful, {failed} failed")

if __name__ == "__main__":

    DATASET_DIR = f'datasets'
    AUGMENT_DIR = f'aug_datasets'
    DATASETS = ["sst2", "sst5", "subj", "rt", "imdb", "trec"]
    NUM_AUG = [32]
    LOW_REGIME = [10, 25, 50]
    METHOD = "ladam"
    RANGE = 15

    file_pairs = []
    for low in LOW_REGIME:
        for num in NUM_AUG:
            for dataset in DATASETS:
                file_pairs = []
                for seed in range(RANGE):
                    input_path = f"../../{DATASET_DIR}/{dataset}/{low}/{seed}/train.tsv" if low else f"../../{DATASET_DIR}/{dataset}/{seed}/train.tsv"
                    output_path = f"../../{AUGMENT_DIR}/{dataset}/{METHOD}/{low}/{seed}/{num}/train.tsv"
                    file_pairs.append((input_path,output_path))
                # Process all files
                process_multiple_files(file_pairs, n_augmentations=num)