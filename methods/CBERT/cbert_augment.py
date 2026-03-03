# Simplify code for looping purpose
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import csv
import os
import shutil
import logging
import random
from tqdm import tqdm
import numpy as np
import torch
from transformers import BertTokenizer
import cbert_utils

# Initialize logger
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def convert_ids_to_str(ids, tokenizer):
    """Converts token_ids into str."""
    tokens = []
    for token_id in ids:
        token = tokenizer._convert_id_to_token(token_id)
        tokens.append(token)
    outputs = cbert_utils.rev_wordpiece(tokens)
    return outputs

def augment_data_with_cbert(data_dir, output_dir, save_model_dir, task_name,
                           bert_model="bert-base-uncased", max_seq_length=512, train_batch_size=4,
                           num_train_epochs=3, seed=42, sample_num=1, sample_ratio=7, temp=1.0, low_regime=25, range_number=15):
    """
    Simplified CBERT data augmentation function
    """
    for index_seed in range(range_number):
        new_data_dir = os.path.join(data_dir, str(low_regime)) if low_regime else os.path.join(data_dir)
        new_data_dir = os.path.join(new_data_dir, str(index_seed))

        # Prepare processors
        AugProcessor = cbert_utils.AugProcessor()
        processors = {
            "imdb": AugProcessor,
            "rt": AugProcessor,
            "sst2": AugProcessor,
            "subj": AugProcessor,
            "sst5": AugProcessor,
            "trec": AugProcessor,
            "adress": AugProcessor,
        }

        if task_name not in processors:
            raise ValueError("Task not found: %s" % (task_name))
        
        processor = processors[task_name]
        label_list = processor.get_labels(task_name)

        # Set random seeds
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Load tokenizer
        tokenizer = BertTokenizer.from_pretrained(bert_model)
        
        def load_model(model_name):
            """Load saved CBERT model"""
            weights_path = os.path.join(save_model_dir, model_name)
            model = torch.load(weights_path)
            return model

        # Setup directories
        new_output_dir = os.path.join(output_dir, task_name)
        new_output_dir = os.path.join(new_output_dir, "cbert")
        new_output_dir = os.path.join(new_output_dir, str(low_regime))
        new_output_dir = os.path.join(new_output_dir, str(index_seed))
        new_output_dir = os.path.join(new_output_dir, str(sample_num))
        
        # Create fresh output directory
        if os.path.exists(new_output_dir):
            shutil.rmtree(new_output_dir)
        os.makedirs(new_output_dir, exist_ok=True)
        
        # Copy original train file as starting point
        save_train_path = os.path.join(new_output_dir, "train.tsv")
        original_data_path = os.path.join(new_data_dir, "train.tsv")

        if os.path.exists(original_data_path):
            shutil.copy(original_data_path, save_train_path)
        else:
            raise FileNotFoundError(f"Original training file not found: {original_data_path}")

        # Prepare training data
        train_examples = processor.get_train_examples(new_data_dir)
        train_features, num_train_steps, train_dataloader = \
            cbert_utils.construct_train_dataloader(train_examples, label_list, max_seq_length, 
                                                train_batch_size, num_train_epochs, tokenizer, device)

        logger.info("***** Running data augmentation *****")
        logger.info("  Task: %s", task_name)
        logger.info("  Num examples = %d", len(train_examples))
        logger.info("  Batch size = %d", train_batch_size)
        logger.info("  Num epochs = %d", int(num_train_epochs))
        logger.info("  Sample ratio = %d", sample_ratio)
        logger.info("  Sample num = %d", sample_num)
        logger.info("  Temperature = %.1f", temp)

        # Get MASK token ID
        MASK_id = cbert_utils.convert_tokens_to_ids(['[MASK]'], tokenizer)[0]
        
        # Open file for writing augmented data (append mode)
        save_train_file = open(save_train_path, 'a', newline='', encoding='utf-8')
        tsv_writer = csv.writer(save_train_file, delimiter='\t')
        
        try:
            torch.cuda.empty_cache()
            
            # Load the corresponding epoch model
            cbert_name = f"{task_name}\\BertForMaskedLM_{low_regime}_{index_seed}"
            model = load_model(cbert_name)
            model.to(device)
            logger.info(f"Loaded model: {cbert_name}")
            
            # Process batches
            for batch_idx, batch in enumerate(tqdm(train_dataloader, desc=f"Model {cbert_name}")):
                model.eval()
                batch = tuple(t.to(device) for t in batch)
                init_ids, _, input_mask, segment_ids, _ = batch
                
                # Calculate input lengths and masked positions
                input_lens = [sum(mask).item() for mask in input_mask]
                masked_idx = [np.random.randint(0, l, max(l // sample_ratio, 1)) for l in input_lens]
                
                # Create masked inputs
                masked_ids = init_ids.clone()
                for i, idx in enumerate(masked_idx):
                    masked_ids[i][idx] = MASK_id
                
                # Get predictions
                with torch.no_grad():
                    predictions = model(masked_ids, input_mask, segment_ids)
                    predictions = torch.nn.functional.softmax(predictions[0] / temp, dim=2)
                
                # Generate augmented samples
                for ids, idx, preds, seg in zip(init_ids, masked_idx, predictions, segment_ids):
                    # Sample from predictions
                    sampled_preds = torch.multinomial(preds, sample_num, replacement=True)[idx]
                    
                    if len(sampled_preds.size()) == 2:
                        sampled_preds = torch.transpose(sampled_preds, 0, 1)
                    
                    for pred in sampled_preds:
                        # Create augmented text
                        aug_ids = ids.clone()
                        aug_ids[idx] = pred
                        new_str = convert_ids_to_str(aug_ids.cpu().numpy(), tokenizer)
                        
                        # Write to file
                        tsv_writer.writerow([new_str, seg[0].item()])
                
                torch.cuda.empty_cache()
            
            # Clean up
            predictions = predictions.detach().cpu()
            model.cpu()
            torch.cuda.empty_cache()
                
        finally:
            save_train_file.close()
        
        logger.info(f"Data augmentation completed. Final dataset saved to: {save_train_path}")
        
        # Count lines in final file
        with open(save_train_path, 'r', encoding='utf-8') as f:
            line_count = sum(1 for line in f)
        logger.info(f"Final dataset contains {line_count} examples")

def augment_multiple_configs():
    """multiple configurations"""
    NUMBERS = [32]
    LOW_REGIMES = [10, 25, 50]
    RANGE = 15
    DATASETS = ["imdb", "rt", "sst2", "sst5", "subj", "trec", "adress"]
    tasks_and_dirs = []
    for dataset in DATASETS:
        tasks_and_dirs.append((dataset, f"..\..\datasets\{dataset}"))

    for num in NUMBERS:
        for low in LOW_REGIMES:
            base_config = {
                'output_dir': r"..\..\aug_datasets",
                'save_model_dir': r"..\..\models\cbert_model",
                'bert_model': "bert-base-uncased",
                'max_seq_length': 512,
                'train_batch_size': 4,
                'num_train_epochs': 4,
                'seed': 42,
                'sample_num': num,
                'sample_ratio': 7,
                'temp': 1.0,
                'low_regime':low,
                'range_number': RANGE
            }
            
            for task_name, data_dir in tasks_and_dirs:
                print(f"\n=== Augmenting {task_name} ===")
                
                config = base_config.copy()
                config.update({
                    'task_name': task_name,
                    'data_dir': data_dir
                })
                
                try:
                    augment_data_with_cbert(**config)
                    print(f"Completed augmentation for {task_name}")
                except Exception as e:
                    print(f"Error augmenting {task_name}: {str(e)}")

if __name__ == "__main__":
    augment_multiple_configs()