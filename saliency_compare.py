import torch
from transformers import AutoTokenizer, BertForSequenceClassification
import spacy
from spacy.tokens import Doc
from cbert import ConditionalBertForMaskedLM
import numpy as np

class Compare:
    def __init__(self, cbert_name, classier_name):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.tokenizer = AutoTokenizer.from_pretrained(cbert_name)
        self.mlm_model = ConditionalBertForMaskedLM.from_pretrained(cbert_name, return_dict_in_generate=True, output_attentions=True).to(self.device)
        self.cls_model = BertForSequenceClassification.from_pretrained(classier_name, output_hidden_states=True).to(self.device)
        self.mlm_model.eval()
        self.cls_model.eval()
        self.nlp = spacy.load("en_core_web_sm")
    
    def _get_raw_attention_output(self, input_ids, attention_mask):
        with torch.no_grad():

            input_ids1 = input_ids.unsqueeze(dim=0).to(self.device)
            attention_mask1 = attention_mask.unsqueeze(dim=0).to(self.device)

            outputs = self.mlm_model(input_ids=input_ids1, attention_mask=attention_mask1)

            attention_score = torch.stack(outputs["attentions"])
            return attention_score
    
    def _compute_attention_word_saliency(self, input_ids, attention_mask ,word_spans: list,strategy: str = "mean_layer_0"):
        """
        Compute word-level saliency from attention maps.

        Args:
            attentions: torch.Tensor of shape (layers, batch, heads, seq_len, seq_len)
            word_spans: list of lists, each word span is indices of its sub-tokens
            strategy: str, one of ["mean_layer_0", "mean_all"...]

        Returns:
            saliency: list[float], word-level importance scores
        """

        attentions = self._get_raw_attention_output(input_ids, attention_mask)

        L, B, H, T, _ = attentions.shape
        assert B == 1, "Expected batch size = 1"

        # (layers, heads, seq_len, seq_len)
        attn = attentions[:,0]  

        if strategy == "mean_layer_0":
            # Average all heads in layer 0
            token_scores = attn[0].mean((0,1))
        
        elif strategy == "mean_all":
            # Average all heads and layer
            token_scores = attn.mean((0,1,2))

        elif strategy == "top_4_layers":
            token_scores = attn[-4:].mean((0,1,2))
        
        elif strategy == "cls_weighted":
            token_scores = attn[-1, :, 0, :].mean(dim=0)
            
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        # Normalize to [0, 1] range
        saliency = [token_scores[span].mean().item() for span in word_spans]
        saliency = np.array(saliency)
        min_val, max_val = saliency.min(), saliency.max()
        saliency = (saliency - min_val) / (max_val - min_val + 1e-8)

        return saliency
    
    def _map_subtokens_to_words(self, input_ids):
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
        word_spans, words = [], []
        current_word, span = "", []
        for i, tok in enumerate(tokens):
            if tok in self.tokenizer.all_special_tokens:
                continue
            if tok.startswith("##"):
                current_word += tok[2:]
                span.append(i)
            else:
                if current_word:
                    words.append(current_word)
                    word_spans.append(span)
                current_word, span = tok, [i]
        if current_word:
            words.append(current_word)
            word_spans.append(span)

            doc = Doc(self.nlp.vocab, words=words)
            for name, proc in self.nlp.pipeline:
                words = proc(doc)
 
        return words, word_spans
    
    def _compute_word_saliency(self, word_spans, token_scores):

        word_saliency = [token_scores[span].mean().item() for span in word_spans]
                
        saliency = np.array(word_saliency)
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
        
        return saliency
    
    def _compute_mlm_integrated_gradients(self, input_ids, attention_mask, token_type_ids, steps=5):
        embeddings_layer = self.mlm_model.get_input_embeddings()

        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        token_type_ids = token_type_ids.to(self.device)
        # 1. Generate Baseline (all zeros/embeddings of [PAD] tokens)
        # Shape: (1, seq_len, embedding_dim)
        input_embeddings = embeddings_layer(input_ids).detach()
        mask_ids = torch.full_like(input_ids, fill_value=self.tokenizer.mask_token_id)
        baseline_embeddings = embeddings_layer(mask_ids).detach()

        # 2. Create interpolated inputs: path from baseline to input
        # Shape: (steps, seq_len, embedding_dim)
        alphas = torch.linspace(0, 1, steps).to(input_embeddings.device)
        # Add dimensions for broadcasting
        alphas = alphas.view(-1, 1, 1) 
        delta = input_embeddings - baseline_embeddings
        interpolated_embeddings = baseline_embeddings + alphas * delta
        interpolated_embeddings.requires_grad_(True)

        # 3. Prepare other inputs (repeated for the batch of steps)
        # We expand these to match the 'steps' dimension
        batch_token_type = token_type_ids.repeat(steps, 1)
        batch_mask = attention_mask.repeat(steps, 1)
        # For MLM, we use the original input_ids as the target "label"
        batch_labels = input_ids.repeat(steps, 1)

        # 4. Forward Pass
        self.mlm_model.zero_grad()
        outputs = self.mlm_model(
            inputs_embeds=interpolated_embeddings,
            token_type_ids=batch_token_type,
            attention_mask=batch_mask,
            mlm_labels=batch_labels,
            output_hidden_states=False,
            output_attentions=False
        )
        
        # We use the total MLM loss as our scalar to differentiate
        loss = outputs["loss"]
        self.mlm_model.zero_grad()
        loss.backward()

        # 5. Integrated Gradients Calculation
        # Average the gradients across the 'steps' dimension
        avg_grads = interpolated_embeddings.grad.mean(dim=0) # (seq_len, embed_dim)
        
        # IG = (input - baseline) * avg_grad
        # We squeeze back to (seq_len, embed_dim)
        ig_per_dim = delta.squeeze(0) * avg_grads
        
        # 6. Aggregate to Token Level 
        token_scores = torch.norm(ig_per_dim, dim=-1)
        
        return token_scores
    
    def _compute_cls_integrated_gradients(self, input_ids, attention_mask, label, steps=5):
        embeddings_layer = self.cls_model.get_input_embeddings()

        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        # 1. Generate Baseline (all zeros/embeddings of [PAD] tokens)
        # Shape: (1, seq_len, embedding_dim)
        input_embeddings = embeddings_layer(input_ids).detach()
        mask_ids = torch.full_like(input_ids, fill_value=self.tokenizer.mask_token_id)
        baseline_embeddings = embeddings_layer(mask_ids).detach()

        # 2. Create interpolated inputs: path from baseline to input
        # Shape: (steps, seq_len, embedding_dim)
        alphas = torch.linspace(0, 1, steps).to(input_embeddings.device)
        # Add dimensions for broadcasting
        alphas = alphas.view(-1, 1, 1) 
        delta = input_embeddings - baseline_embeddings
        interpolated_embeddings = baseline_embeddings + alphas * delta
        interpolated_embeddings.requires_grad_(True)

        # 3. Prepare other inputs (repeated for the batch of steps)
        # We expand these to match the 'steps' dimension
        batch_mask = attention_mask.repeat(steps, 1)

        # 4. Forward Pass
        self.cls_model.zero_grad()
        outputs = self.cls_model(
            inputs_embeds=interpolated_embeddings,
            attention_mask=batch_mask
        )
        
        # logits: (steps, num_classes)
        #target_output = outputs["logits"][:, label]
        #target_output.sum().backward()

        probs = torch.nn.functional.softmax(outputs["logits"], dim=-1)
        target_probs = probs[:, label]
        target_probs.sum().backward()

        # 5. Integrated Gradients Calculation
        # Average the gradients across the 'steps' dimension
        avg_grads = interpolated_embeddings.grad.mean(dim=0) # (seq_len, embed_dim)
        
        # IG = (input - baseline) * avg_grad
        # We squeeze back to (seq_len, embed_dim)
        ig_per_dim = delta.squeeze(0) * avg_grads
        
        # 6. Aggregate to Token Level 
        token_scores = torch.norm(ig_per_dim, dim=-1)
        
        return token_scores
    
    def _cls_embedding(self, input_ids, attention_mask):
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        outputs = self.cls_model(input_ids=input_ids, attention_mask=attention_mask,output_hidden_states=True)

        last_hidden_states = outputs.hidden_states[-1]
        cls_embedding = last_hidden_states[:, 0, :]
        return cls_embedding