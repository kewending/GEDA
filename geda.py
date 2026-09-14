import torch
from transformers import AutoTokenizer
import spacy
from spacy.tokens import Doc
import numpy as np
from itertools import combinations, islice
from typing import List, Tuple
from cbert import ConditionalBertForMaskedLM
import warnings
from transformers import logging
from math import ceil
warnings.filterwarnings("ignore", message=".*generative capabilities.*")
warnings.filterwarnings("ignore", message=".*were not used when initializing.*")
warnings.filterwarnings("ignore", message=".*1Torch was not compiled with flash attention.*")
logging.set_verbosity_error()

class Augmenter:
    """
    Augments text by applying EDA four operation: Replacement, Insertion, Swap and Delection guided by CBERT
    """
    def __init__(self, model_name='bert-base-uncased', alpha_r=0.15, alpha_i=0.15, alpha_s=0.15, alpha_d=0.15, num_aug=4, r_high=100, i_high=100, s_high = 100, d_high=40):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.mlm_model = ConditionalBertForMaskedLM.from_pretrained(model_name, return_dict_in_generate=True, output_attentions=True).to(self.device)
        self.nlp = spacy.load("en_core_web_sm")
        self.mlm_model.eval()
        self.excluded_POS = {"NUM", "PUNCT", "SYM"} #, "DET"} # Define POS tags to include (Universal POS tags) https://universaldependencies.org/u/pos/
        self.included_POS = {"NOUN", "VERB", "ADJ", "ADV", "INTJ", "PROPN"} #"ADP"

        # AGEDA parameters
        self.alpha_r = alpha_r
        self.alpha_i = alpha_i
        self.alpha_s = alpha_s
        self.alpha_d = alpha_d

        self.num_aug = num_aug
        self.max_len = 512 # Max BERT sequence length

        self.r_high = r_high 
        self.i_high = i_high 
        self.s_high = s_high 
        self.d_high = d_high 

    def Attention_EDA(self, input_ids, attention_mask, token_type_ids):
        # 1. Setup & Saliency
        words, word_spans = self._map_subtokens_to_words(input_ids)
        original_text = self.tokenizer.decode(input_ids, skip_special_tokens=True)
        #saliency = self._compute_word_saliency_ig(word_spans, input_ids, attention_mask, token_type_ids)
        saliency = self._compute_attention_word_saliency(input_ids, attention_mask ,word_spans)

        # 2. Collect sorted lists from each operation
        # Each list is already internally sorted
        tech_lists = []
        if self.alpha_r > 0: tech_lists.append(self.Replacement(input_ids, attention_mask, token_type_ids, words, word_spans, saliency))
        if self.alpha_i > 0: tech_lists.append(self.Insertion(input_ids, attention_mask, token_type_ids, words, word_spans, saliency))
        if self.alpha_s > 0: tech_lists.append(self.Swap(words, saliency))
        if self.alpha_d > 0: tech_lists.append(self.Deletion(words, saliency))

        # 3. Interleave the lists deterministically
        combined_ordered_list = []
        # Find the maximum length to ensure we exhaust all lists
        max_len = max([len(l) for l in tech_lists]) if tech_lists else 0
        
        for i in range(max_len):
            for t_list in tech_lists:
                if i < len(t_list):
                    label, text = t_list[i]
                    combined_ordered_list.append((label, text))

        # 4. Final Selection & Deduplication
        final_output = []
        seen = {original_text}
        for label, text in combined_ordered_list:
            if text not in seen:
                final_output.append((label, text))
                seen.add(text)
            
            if len(final_output) >= self.num_aug:
                break

        # 5. Always include the original
        final_output.append(("o", original_text))
        
        return final_output

    # Helper Function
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
    
    def _compute_integrated_gradients(self, input_ids, attention_mask, token_type_ids, steps=5):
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
    
    def _compute_word_saliency_ig(self, word_spans, input_ids, attention_mask, token_type_ids, steps=5):

        token_scores = self._compute_integrated_gradients(input_ids, attention_mask, token_type_ids, steps)

        word_saliency = [token_scores[span].mean().item() for span in word_spans]
                
        saliency = np.array(word_saliency)
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
        
        return saliency
      
########################################################################
# Guilded Word Replacement
# Word filtered by both of POS and Word Saliency
########################################################################
    def Replacement(self, input_ids, attention_mask, token_type_ids, words, word_spans, saliency):
        augmented_texts = self.replacement_pipeline(input_ids, attention_mask, token_type_ids, words, word_spans, saliency)
        return augmented_texts

    def select_word_to_replace(self, words, word_spans, saliency):

        high = self.r_high*0.01

        candidates = [(s, ws, w) for (s, ws, w) in zip(saliency, word_spans, words) if (s <= high) and (w.pos_ in self.included_POS)]

        return candidates

    def replacement_pipeline(self, input_ids, attention_mask, token_type_ids, words, word_spans, saliency):
        """
        Complete deterministic replacement pipeline with verbose logging.
        """
        
        # 1. Determine number of words to replace (k)
        num_words = len(words)
        k = max(1, int(self.alpha_r * num_words))

        # 2. Filter candidates (IG Score + POS Tag)
        # candidates: list of (saliency, span, word_text)
        candidates = self.select_word_to_replace(words, word_spans, saliency)
        # Sort by saliency descending for deterministic priority
        candidates = sorted(candidates, key=lambda x: x[0], reverse=True)
        
        if not candidates:
            return []

        # 3. Generate Masking Patterns
        #patterns = list(combinations(candidates, min(k, len(candidates))))[:self.num_aug]
        iterator = combinations(candidates, min(k, len(candidates)))
        patterns = list(islice(iterator, self.num_aug))
        num_patterns = len(patterns)

        batched_input_ids = []
        batched_masks = []
        batched_types = []
        pattern_metadata = [] # To remember which indices were masked in which row

        mask_id = self.tokenizer.mask_token_id

        for pattern in patterns:
            scores, spans, pattern_words = zip(*pattern)
            flat_mask_indices = sum(spans, [])
            
            m_ids = input_ids.clone()
            m_ids[flat_mask_indices] = mask_id
            
            batched_input_ids.append(m_ids)
            batched_masks.append(attention_mask)
            batched_types.append(token_type_ids)
            pattern_metadata.append({
                "spans": spans, 
                "orig_words": [w.text for w in pattern_words],
                "mask_indices": flat_mask_indices
            })
        
        # 4. Single Batch Forward Pass
        with torch.no_grad():
            batch_tensor = torch.stack(batched_input_ids).to(self.device)
            batch_mask = torch.stack(batched_masks).to(self.device)
            batch_type = torch.stack(batched_types).to(self.device)
            
            outputs = self.mlm_model(input_ids=batch_tensor, attention_mask=batch_mask, token_type_ids=batch_type)
            all_logits = outputs["logits"] # Shape: (num_patterns, seq_len, vocab_size

        
        # 5. Generate Augmented Sentences from Batch
        # If we have 4 patterns and need 8 sentences, we need 2 suggestions per mask
        reps_per_pattern = ceil(self.num_aug / num_patterns)
        final_augmented_results = []

        for i, meta in enumerate(pattern_metadata):
            logits = all_logits[i] # Logits for this specific masking pattern
            
            pattern_variants = []
            for r in range(reps_per_pattern):
                temp_ids = input_ids.clone()

                for span in meta["spans"]:
                    for i in range(len(span)):
                        target_idx = span[i]
                        probs = torch.softmax(logits[target_idx], dim=-1)
                        
                        # Get Top candidates (plus buffer for filter)
                        top_vals, top_idx = torch.topk(probs, k=reps_per_pattern + 2)
                        
                        # Filter out original word
                        valid_replacements = [(idx.item(), val.item()) for val, idx in zip(top_vals, top_idx) if idx != input_ids[target_idx]]
                        
                        # Pick deterministic replacement r
                        sel_idx, sel_prob = valid_replacements[min(r, len(valid_replacements)-1)]
                        temp_ids[target_idx] = sel_idx

                new_text = self.tokenizer.decode(temp_ids, skip_special_tokens=True)
                pattern_variants.append(("r", new_text))
                
            final_augmented_results.extend(pattern_variants)
        
        return final_augmented_results
########################################################################
# Guilded Word Insertion
# Insert [MASK] guilded by Local Saliency 
########################################################################
    def Insertion(self, input_ids, attention_mask, token_type_ids, words, word_spans, saliency):
        num_words = len(words)
        k = max(1, int(self.alpha_i*num_words))
        insertion_idx, insert_word_index, scores = self.calculate_insertion_scores(saliency=saliency,word_spans=word_spans,words=words)

        iterator = combinations(insertion_idx, min(k, len(insertion_idx)))
        patterns = list(islice(iterator, self.num_aug))

        augmented_texts = self.get_insert_texts(patterns, input_ids, attention_mask, token_type_ids)
        return augmented_texts

    def calculate_insertion_scores(self, saliency: List[float], 
                             word_spans: List[List[int]], 
                             words: List,
                             window_size: int = 2) -> List[Tuple[int, float]]:
        """
        Calculate insertion point scores based on local attention density.
        
        Args:
            saliency: List of aggregated attention scores for each word
            word_spans: List of BERT token indices for each word (e.g., [[1,2], [3], [4,5,6]])
            words: word in the sentence
            window_size: Window size for calculating local density (default=2)
            
        Returns:
            List of tuples (bert_token_index, insertion_score) sorted by score (descending)
            where bert_token_index is the position to insert [MASK] token
        """
        
        # Validate inputs
        num_words = len(words)

        assert len(saliency) == num_words, "Saliency scores length must match num_words"
        assert len(word_spans) == num_words, "Word spans length must match num_words"
        assert window_size >= 1, "Window size must be at least 1"
        
        insertion_points = []
        
        # Calculate insertion scores for each potential position
        for word_idx in range(num_words + 1):  # +1 because we can insert after the last word
            
            # Determine BERT token index for insertion
            if word_idx == 0:
                # Insert before the first word (after [CLS] token)
                bert_token_idx = word_spans[0][0]
            elif word_idx == num_words:
                # Insert after the last word (before [SEP] token)
                bert_token_idx = word_spans[-1][-1] + 1
            else:
                # Insert between words (after previous word, before current word)
                bert_token_idx = word_spans[word_idx][0]
            
            # Calculate local attention density
            local_density = self.calculate_local_density(
                word_idx, saliency, window_size, num_words
            )
            
            insertion_points.append((bert_token_idx, word_idx, local_density))

        # Min-Max Normalization
        densities = [item[2] for item in insertion_points]
        min_d, max_d = min(densities), max(densities)
        denom = max_d - min_d + 1e-8 

        new_insertion_points = [
            (b, w, (d - min_d) / denom if denom > 0 else 0.0) 
            for b, w, d in insertion_points
        ]

        # Sort by insertion score (descending order - highest scores first)
        new_insertion_points.sort(key=lambda x: x[-1], reverse=True)
        filtered = []
        
        for bert_idx, word_idx, score in new_insertion_points:
            if  score <= self.i_high*0.01:
                filtered.append((bert_idx, word_idx, score))
        
        return zip(*filtered)

    def calculate_local_density(self, position: int, 
                            saliency: List[float], 
                            window_size: int, 
                            num_words: int) -> float:
        """
        Calculate local attention density around a given insertion position.
        
        Args:
            position: Word position where we want to insert (0 to num_words)
            saliency: List of attention scores for each word
            window_size: Number of words to consider on each side
            num_words: Total number of words
            
        Returns:
            Local density score (average attention of surrounding words)
        """
        
        # Define the window boundaries
        # For insertion at position i, we consider words [i-window_size, i+window_size-1]
        start_word = max(0, position - window_size)
        end_word = min(num_words - 1, position + window_size - 1)
        
        # Handle edge cases for insertion at boundaries
        if position == 0:
            # Inserting before first word - consider words [0, window_size*2-1]
            start_word = 0
            end_word = min(num_words - 1, window_size * 2 - 1)
        elif position == num_words:
            # Inserting after last word - consider words [num_words-window_size*2, num_words-1]
            start_word = max(0, num_words - window_size * 2)
            end_word = num_words - 1
        
        # Extract attention scores for the window
        window_scores = []
        for word_idx in range(start_word, end_word + 1):
            if 0 <= word_idx < len(saliency):
                window_scores.append(saliency[word_idx])
        
        # Return average attention (local density)
        return np.mean(window_scores) if window_scores else 0.0

    def get_insert_texts(self, generate_patterns, input_ids, attention_mask, token_type_ids):
        """
        Generates possible tokens to fill the [MASK] at the given position.
        """
        batched_indexs = []
        batched_input_ids = []
        batched_attentions = []
        batched_token_types = []
        final_augmented_texts = []
        mask_id = self.tokenizer.mask_token_id

        if not generate_patterns:
            return final_augmented_texts

        for pattern in generate_patterns:
            masked_ids = input_ids.clone().numpy()
            masked_attentions = attention_mask.clone().numpy()
            masked_types = token_type_ids.clone().numpy()

            masked_ids = np.insert(masked_ids, pattern, mask_id)[:self.max_len]
            masked_attentions = np.insert(masked_attentions, pattern, 1)[:self.max_len]
            masked_types = np.insert(masked_types, pattern, masked_types[0])[:self.max_len]

            indices = np.where(masked_ids == mask_id)[0]

            batched_indexs.append(indices)
            batched_input_ids.append(torch.tensor(masked_ids))
            batched_attentions.append(torch.tensor(masked_attentions))
            batched_token_types.append(torch.tensor(masked_types))
        
        with torch.no_grad():
            # Stack all masked sentences into a single batch tensor
            batch_tensor = torch.stack(batched_input_ids).to(self.device)
            batch_mask = torch.stack(batched_attentions).to(self.device)
            batch_type = torch.stack(batched_token_types).to(self.device)
            outputs = self.mlm_model(
                input_ids=batch_tensor,
                attention_mask=batch_mask,
                token_type_ids=batch_type
            )

            predictions = torch.softmax(outputs["logits"], dim=-1)
        
        # Generate augmented samples
        reps_per_pattern = ceil(self.num_aug / len(generate_patterns))

        for r in range(reps_per_pattern):
            for idx, ids, preds, in zip(batched_indexs, batched_input_ids, predictions):
                # Get predictions for the masked position
                position_preds = preds[idx]  # Shape: [num_masked, vocab_size]
                for position_pred, id in zip(position_preds, idx):

                    top_vals, top_idx = torch.topk(position_pred, k=reps_per_pattern)

                    # maybe good to apply a filter or all good
                    valid_replacements = [(idx.item(), val.item()) for val, idx in zip(top_vals, top_idx) if val >= 0]

                    # Pick deterministic replacement r
                    sel_idx, sel_prob = valid_replacements[min(r, len(valid_replacements)-1)]
                    ids[id] = sel_idx

                new_text = self.tokenizer.decode(ids, skip_special_tokens=True)

                final_augmented_texts.append(("i", new_text))

        # Remove duplicate text
        final_augmented_texts = list({s: (x, s) for x, s in final_augmented_texts}.values())
        return final_augmented_texts

########################################################################
# Guilded Word Swap
# Swap word guilded by Saliency and POS
########################################################################
    def Swap(self, words, saliency):
        """
        Generates distinct augmented sentences using Attention-Guided Swap.
        """
        # 1. Compatibility Groups
        compatibility_groups = {
            "Group1": {"ADJ", "ADV"},
            "Group2": {"NOUN", "PROPN"},
            "Group3": {"VERB", "INTJ"}
        }
        pos_to_group = {pos: gid for gid, pset in compatibility_groups.items() for pos in pset}
        
        # 2. Identify Candidates
        candidates = []
        for i in range(len(words)):
            if words[i].pos_ in pos_to_group and saliency[i] <= self.s_high:
                candidates.append({
                    'index': i, 
                    'saliency': saliency[i], 
                    'group': pos_to_group[words[i].pos_]
                })

        if len(candidates) < 2:
            return [ ]

        # 3. Score all valid pairs
        possible_pairs = []
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                c1, c2 = candidates[i], candidates[j]
                att_diff = abs(c1['saliency'] - c2['saliency'])
                # Only allow swaps within the same Compatibility Group for quality
                if c1['group'] == c2['group']:
                    # We use 1 / (diff + epsilon) so smaller diffs have higher weights
                    weight = 1.0 / (att_diff + 1e-6)
                    possible_pairs.append({'indices': (c1['index'], c2['index']), 'weight': weight})

        if not possible_pairs:
            return [ ]
        
        possible_pairs.sort(key=lambda x: x["weight"], reverse=True)
        
        # 4. Generate Unique Sentences (Greedy Deterministic)
        augmented_sentences = set()
        n_swaps_per_sent = max(1, int((self.alpha_s * len(words)) / 2))
        
        # possible_pairs is already sorted by weight descending
        # We use each pair as a "seed" for a new sentence to ensure diversity
        for seed_idx in range(len(possible_pairs)):
            if len(augmented_sentences) >= self.num_aug:
                break
                
            current_words = [w.text for w in words]
            used_indices = set()
            
            # 1. Force the 'seed' swap first to ensure this sentence is unique
            seed_pair = possible_pairs[seed_idx]['indices']
            current_words[seed_pair[0]], current_words[seed_pair[1]] = \
                current_words[seed_pair[1]], current_words[seed_pair[0]]
            
            used_indices.add(seed_pair[0])
            used_indices.add(seed_pair[1])
            swaps_count = 1
            
            # 2. Fill the remaining swap quota greedily from the top of the list
            if swaps_count < n_swaps_per_sent:
                for next_idx in range(len(possible_pairs)):
                    # Skip the seed we already used
                    if next_idx == seed_idx:
                        continue
                        
                    pair = possible_pairs[next_idx]['indices']
                    # Greedy check: can we use this pair?
                    if pair[0] not in used_indices and pair[1] not in used_indices:
                        current_words[pair[0]], current_words[pair[1]] = \
                            current_words[pair[1]], current_words[pair[0]]
                        
                        used_indices.add(pair[0])
                        used_indices.add(pair[1])
                        swaps_count += 1
                        
                    if swaps_count >= n_swaps_per_sent:
                        break
            
            # 3. Add to set (handles cases where different pairs result in same string)
            new_sentence = " ".join(current_words)
            if new_sentence not in augmented_sentences:
                augmented_sentences.add(new_sentence)

        results = list(augmented_sentences)
        augmented_texts = [("s", sentence) for sentence in results]
        return augmented_texts

########################################################################
# Guilded Word Deletion 
# Delete word filtered by Word Saliency
########################################################################
    def Deletion(self, words, saliency):
        num_words = len(words)
        number_of_delete = int(self.alpha_d*num_words)
        candidates = self.select_word_to_delete(words=words, saliency=saliency)
        return self.generate_delete_texts(candidates=candidates, number_of_delete=number_of_delete, words=words)

    def select_word_to_delete(self, words, saliency):

        high = self.d_high*0.01

        candidates = [(i,w,s) for (i,w,s) in zip(range(len(words)), words, saliency) if s <= high and (w.pos_ not in self.excluded_POS)]

        sorted_candidates = sorted(candidates, key=lambda x: x[2], reverse=True)

        return sorted_candidates
    
    def generate_delete_texts(self, candidates, number_of_delete, words):
        """
        Greedily generates distinct deleted sentences by ranking combinations
        based on their total cumulative saliency.
        """
        augmented_sentences = []
        if not candidates or number_of_delete <= 0:
            return augmented_sentences

        # 1. Generate unique combinations of size 'number_of_delete'
        # candidates item: (original_index, word_object, saliency_score)
        iterator = combinations(candidates, min(number_of_delete, len(candidates)))
        patterns = list(islice(iterator, self.num_aug))

        for pattern in patterns:
            original_index, word_object, saliency_score = zip(*pattern)
            remaining_words = [
                words[j].text for j in range(len(words)) 
                if j not in original_index
            ]
            new_sentence = " ".join(remaining_words)
            augmented_sentences.append(("d", new_sentence))

        return augmented_sentences