import torch
import torch.nn as nn
from typing import Optional, Dict, Any, List, Union
from transformers import (
    BertConfig,
    BertForMaskedLM,
    BertTokenizerFast,
    Trainer,
    TrainingArguments,
)
import os
import pandas as pd
from datasets import Dataset, DatasetDict
import shutil

# ---------------------------
#  Model: Conditional BERT
# ---------------------------
class ConditionalBertForMaskedLM(BertForMaskedLM):
    """
    CBERT: - conditional MLM head (token_type_ids = label)
    """

    def __init__(
        self,
        config: BertConfig,
        num_labels: int = None,
    ):
        # ensure token-type vocab is large enough to index all labels
        if num_labels:
            config.type_vocab_size = num_labels
            self.num_labels = num_labels
        else:
            self.num_labels = config.type_vocab_size

        super().__init__(config)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        mlm_labels: Optional[torch.LongTensor] = None,
        output_hidden_states: Optional[bool] = True,
        output_attentions: Optional[bool] = True,
        return_dict: Optional[bool] = True,
        **kwargs
    ) -> Dict[str, Any]:
        # Forward through BERT encoder
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            return_dict=return_dict,
            **kwargs
        )

        sequence_output = outputs.last_hidden_state  # (B, T, H)

        # MLM head (from parent)
        mlm_logits = self.cls(sequence_output)  # (B, T, vocab_size)

        # Compute losses
        mlm_loss = None

        if mlm_labels is not None:
            mlm_loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            mlm_loss = mlm_loss_fct(mlm_logits.view(-1, mlm_logits.size(-1)), mlm_labels.view(-1))

        return {
            "loss":mlm_loss,
            "logits":mlm_logits,
            "hidden_states":outputs.hidden_states,
            "attentions":outputs.attentions
        }

def preprocess_function(examples, tokenizer, max_length=512):
    cls_labels  = torch.tensor(examples["label"], dtype=torch.long)
    # Tokenize the entire batch at once
    encoding = tokenizer(
        examples["text"],
        padding='max_length',
        truncation=True,
        max_length=max_length,
        return_tensors='pt'
    )

    # Vectorized token_type_ids: set positions where attention_mask == 1 to label
    # attention_mask shape: [batch_size, seq_len]
    token_type_ids = encoding["attention_mask"].clone()
    # Expand labels to match the sequence length
    expanded_labels = cls_labels.unsqueeze(1).expand(-1, max_length)
    token_type_ids = torch.where(encoding["attention_mask"] == 1, expanded_labels, token_type_ids)

    return {
        "input_ids": encoding["input_ids"],
        "token_type_ids": token_type_ids,
        "attention_mask": encoding["attention_mask"],
        "cls_label": cls_labels
    }

# ---------------------------
#  Data collator for CBERT
# ---------------------------
class CBertDataCollator:
    """
    Data collator for CBERT:
      - Applies MLM masking (80% [MASK], 10% keep original)
      - Uses existing token_type_ids (label-conditioned)
      - Returns batch dict with mlm_labels and cls_label
    """

    def __init__(self, tokenizer, mlm_probability: float = 0.15):
        self.tokenizer = tokenizer
        self.mlm_probability = mlm_probability

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Convert list of dicts → dict of tensors
        batch = {}
        for key in features[0].keys():
            batch[key] = torch.stack([torch.tensor(f[key], dtype=torch.long) for f in features])

        # Prepare inputs for MLM
        input_ids = batch["input_ids"].clone()
        labels = input_ids.clone()

        # Create masking probability matrix
        probability_matrix = torch.full(labels.shape, self.mlm_probability)
        special_tokens_mask = [
            self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True)
            for val in labels.tolist()
        ]
        special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)

        # Decide which tokens to mask
        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100  # ignore loss for unmasked tokens

        # Replace 80% of masked tokens with [MASK]
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)

        # Replace 10% of masked tokens with random tokens
        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]

        # The remaining 10% of masked tokens keep original 

        # Overwrite input_ids in batch with masked version
        batch["input_ids"] = input_ids
        batch["mlm_labels"] = labels  # for conditional MLM head
        
        # token_type_ids and cls_label already set in preprocessing
        return batch

# ---------------------------
#  Training snippet
# ---------------------------
def main(input_dic, output_dic, pretrain_name="bert-base-uncased", num_labels=2, temp = "temp/"):
    
    tokenizer = BertTokenizerFast.from_pretrained(pretrain_name)
    config = BertConfig.from_pretrained(pretrain_name)
    train_path = os.path.join(input_dic, "train.tsv")
    df_train = pd.read_csv(train_path, sep='\t')
    raw_dataset = DatasetDict({
        "train": Dataset.from_pandas(df_train, preserve_index=False)
    })

    # Dataset
    tokenized_dataset = raw_dataset.map(
        lambda examples: preprocess_function(examples, tokenizer=tokenizer, max_length=512),
        batched=True,
        remove_columns=raw_dataset["train"].column_names,
        load_from_cache_file=True  
    )

    train = tokenized_dataset['train'].shuffle(seed=42)

    data_collator = CBertDataCollator(tokenizer=tokenizer, mlm_probability=0.15)

    model = ConditionalBertForMaskedLM.from_pretrained(
        pretrain_name,
        config=config,
        num_labels=num_labels,
        ignore_mismatched_sizes=True
    )

    training_args = TrainingArguments(
        output_dir=temp,
        overwrite_output_dir=True,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=3,
        learning_rate=5e-5,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(f"{output_dic}")

    shutil.rmtree(temp)  # deletes folder and everything inside it

if __name__ == "__main__":
    MODEL_NAME = 'bert-base-uncased'
    DATASET_DIR = f'datasets'
    TEMP_DIR = f"temp"
    DATASETS = ["sst2", "sst5", "subj", "rt", "imdb", "trec"]
    LOW_REGIME = [25]
    RANGE = 15

    for low in LOW_REGIME:
        for dataset in DATASETS:
            for seed in range(RANGE):
                input_dic = f"{DATASET_DIR}/{dataset}/{low}/{seed}" 
                output_dic = f"models/cbert/{dataset}_{low}_{seed}"
                if dataset == "sst5":
                    num_labels = 5
                elif dataset == "trec":
                    num_labels = 6
                else:
                    num_labels = 2
                
                temp = f"{TEMP_DIR}/{dataset}_{low}_{seed}"
                main(input_dic, output_dic, pretrain_name=MODEL_NAME, num_labels=num_labels, temp=temp)