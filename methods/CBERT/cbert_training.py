# Simplify code for looping purpose
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import os
import logging
import random
from tqdm import trange
import numpy as np
import torch
from transformers import BertTokenizer, BertForMaskedLM
import cbert_utils

# Initialize logger
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_cbert_model(data_dir, save_model_dir, task_name, 
                     bert_model="bert-base-uncased", max_seq_length=512, train_batch_size=4, learning_rate=5e-5,
                     num_train_epochs=3.0, seed=42, low_regime=25, range_number=15):
    """
    Simplified CBERT training function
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
            "adress": AugProcessor
        }

        if task_name not in processors:
            raise ValueError("Task not found: %s" % (task_name))
        
        processor = processors[task_name]
        label_list = processor.get_labels(task_name)

        # Set random seeds
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # Load tokenizer and model
        tokenizer = BertTokenizer.from_pretrained(bert_model)
        model = BertForMaskedLM.from_pretrained(bert_model)

        # Adjust embeddings for specific tasks
        if task_name == 'sst5':
            model.bert.embeddings.token_type_embeddings = torch.nn.Embedding(5, 768)
            model.bert.embeddings.token_type_embeddings.weight.data.normal_(mean=0.0, std=0.02)
        elif task_name == 'trec':
            model.bert.embeddings.token_type_embeddings = torch.nn.Embedding(6, 768)
            model.bert.embeddings.token_type_embeddings.weight.data.normal_(mean=0.0, std=0.02)

        # Create output directories
        new_save_model_dir = os.path.join(save_model_dir, task_name)
        os.makedirs(new_save_model_dir, exist_ok=True)

        # Prepare training data
        train_examples = processor.get_train_examples(new_data_dir)
        train_features, num_train_steps, train_dataloader = \
            cbert_utils.construct_train_dataloader(train_examples, label_list, max_seq_length, 
                                                train_batch_size, num_train_epochs, tokenizer, device)

        # Move model to GPU if available
        model.to(device)

        logger.info("***** Running training *****")
        logger.info("  Task: %s", task_name)
        logger.info("  Num examples = %d", len(train_features))
        logger.info("  Batch size = %d", train_batch_size)
        logger.info("  Num steps = %d", num_train_steps)
        logger.info("  Num epochs = %.1f", num_train_epochs)

        # Setup optimizer
        param_optimizer = list(model.named_parameters())
        no_decay = ['bias', 'gamma', 'beta']
        optimizer_grouped_parameters = [
            {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 
            'weight_decay': 0.01},
            {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 
            'weight_decay': 0.0}
        ]
        optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=learning_rate)
        model.train()

        # Training loop
        for epoch in trange(int(num_train_epochs), desc="Epoch"):
            avg_loss = 0.
            step_count = 0

            for step, batch in enumerate(train_dataloader):
                batch = tuple(t.to(device) for t in batch)
                _, input_ids, input_mask, segment_ids, masked_ids = batch
                
                # Forward pass
                optimizer.zero_grad() 
                outputs = model(input_ids=input_ids, attention_mask=input_mask, 
                            token_type_ids=segment_ids, labels=masked_ids)
                loss = outputs[0]
                
                # Backward pass
                loss.backward()
                avg_loss += loss.item()
                step_count += 1
                optimizer.step()
                
                # Print average loss every 50 steps
                if (step + 1) % 50 == 0:
                    print(f"Epoch {epoch + 1}, Step {step + 1}, avg_loss: {avg_loss / 50:.4f}")
                    avg_loss = 0
                    step_count = 0

        # Save only the final model
        save_model_name = f"BertForMaskedLM_{low_regime}_{index_seed}"
        save_model_path = os.path.join(new_save_model_dir, save_model_name)
        torch.save(model, save_model_path)
        logger.info(f"Final model saved to: {save_model_path}")

# multiple configurations
def train_multiple_configs():
    LOW_REGIMES = [10, 25, 50]
    for low in LOW_REGIMES:
        base_config = {
            'save_model_dir': r"..\..\models\cbert_model",
            'bert_model': "bert-base-uncased",
            'max_seq_length': 512,
            'train_batch_size': 4,
            'learning_rate': 5e-5,
            'num_train_epochs': 3.0,
            'seed': 42,
            'low_regime': low,
            'range_number': 15
        }
        
        # Loop through different datasets
        tasks_and_dirs = [
            ("imdb", r"..\..\datasets\imdb"),
            ("rt", r"..\..\datasets\rt"),
            ("sst2", r"..\..\datasets\sst2"),
            ("sst5", r"..\..\datasets\sst5"),
            ("subj", r"..\..\datasets\subj"),
            ("trec", r"..\..\datasets\trec")
            # ("adress", r"..\..\datasets\adress")
        ]
        
        for task_name, data_dir in tasks_and_dirs:
            print(f"\n=== Training {task_name} ===")
            config = base_config.copy()
            config['task_name'] = task_name
            config['data_dir'] = data_dir
            
            train_cbert_model(**config)
            print(f"Completed training for {task_name}.")

if __name__ == "__main__":
    train_multiple_configs()