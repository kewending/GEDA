# Update code to work with multiple tsv file input and output
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForMaskedLM
import pandas as pd
import os
from pathlib import Path
from utils_new import hf_masked_encode, hf_reconstruction_prob_tok, fill_batch

def gen_neighborhood(args):
    # initialize seed
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    # load model and tokenizer
    r_model = AutoModelForMaskedLM.from_pretrained(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    r_model.eval()
    if torch.cuda.is_available():
        r_model.cuda()

    # remove unused vocab and special ids from sampling
    softmax_mask = np.full(len(tokenizer.vocab), False)
    softmax_mask[tokenizer.all_special_ids] = True
    for k, v in tokenizer.vocab.items():
        if '[unused' in k:
            softmax_mask[v] = True

    # Process multiple input files
    for input_path, output_path in zip(args.input_files, args.output_files):
        print(f"Processing {input_path} -> {output_path}")
        
        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}")
        
        # Load TSV file
        try:
            df = pd.read_csv(input_path, sep='\t')
            print(f"Loaded {len(df)} rows from {input_path}")
            print(f"Columns: {df.columns.tolist()}")
        except Exception as e:
            print(f"Error loading {input_path}: {e}")
            continue
            
        # Check required columns
        if args.text_column not in df.columns:
            print(f"Error: Column '{args.text_column}' not found in {input_path}")
            continue
            
        if args.label_column and args.label_column not in df.columns:
            print(f"Error: Column '{args.label_column}' not found in {input_path}")
            continue

        # Prepare data
        texts = df[args.text_column].astype(str).tolist()
        if args.label_column:
            labels = df[args.label_column].astype(str).tolist()
        else:
            labels = ['0'] * len(texts)

        # Convert to expected format for existing code
        lines = [[[text] for text in texts]]
        num_lines = len(texts)

        # Load context if specified
        contexts = None
        if args.context_column and args.context_column in df.columns:
            context_texts = df[args.context_column].astype(str).tolist()
            contexts = [[[context] for context in context_texts]]

        # Shard the input and labels if needed
        if args.num_shards > 1:
            shard_start = (int(num_lines/args.num_shards) + 1) * args.shard
            shard_end = min((int(num_lines/args.num_shards) + 1) * (args.shard + 1), num_lines)
            lines = [s_list[shard_start:shard_end] for s_list in lines]
            labels = labels[shard_start:shard_end]
            if contexts:
                contexts = [c_list[shard_start:shard_end] for c_list in contexts]

        # Prepare output data storage
        augmented_data = []
        
        # Add original sentences to output
        if args.include_original:
            for text, label in zip([s[0] for s in lines[0]], labels):
                augmented_data.append({
                    args.text_column: text,
                    args.label_column if args.label_column else 'label': label,
                    'augmentation_type': 'original'
                })

        # sentences and labels to process
        sents = []
        l = []
        context_list = [] if contexts is not None else None

        # number sentences generated
        num_gen = []
        # sentence index to noise from
        gen_index = []
        # number of tries generating a new sentence
        num_tries = []
        # next sentence index to draw from
        next_sent = 0

        sents, l, context_list, next_sent, num_gen, num_tries, gen_index = \
                fill_batch(args,
                           tokenizer,
                           sents,
                           l,
                           context_list,
                           lines,
                           contexts,
                           labels,
                           next_sent,
                           num_gen,
                           num_tries,
                           gen_index)


        # main augmentation loop
        while (sents != []):
            print(f"Next sentence index to draw: {next_sent}")
            # remove any sentences that are done generating
            for i in range(len(num_gen))[::-1]:
                if num_gen[i] == args.num_samples or num_tries[i] > args.max_tries:
                    # get sent info
                    gen_sents = sents.pop(i)
                    num_gen.pop(i)
                    gen_index.pop(i)
                    num_tries.pop(i)
                    label = l.pop(i)

                    # add generated sentences to output data
                    for sg in gen_sents[1:]:  # Skip original sentence (index 0)
                        augmented_text = '\t'.join([repr(val)[1:-1] for val in sg]) if len(sg) > 1 else sg[0]
                        augmented_data.append({
                            args.text_column: augmented_text,
                            args.label_column if args.label_column else 'label': label,
                            'augmentation_type': 'generated'
                        })

            # fill batch
            sents, l, context_list, next_sent, num_gen, num_tries, gen_index = \
                    fill_batch(args,
                               tokenizer,
                               sents,
                               l,
                               context_list,
                               lines,
                               contexts,
                               labels,
                               next_sent,
                               num_gen,
                               num_tries,
                               gen_index)

            # break if done dumping
            if len(sents) == 0:
                break

            # build batch
            toks = []
            masks = []
            attention_masks = []

            for i in range(len(gen_index)):
                s = sents[i][gen_index[i]]
                c = context_list[i] if context_list is not None else None
                tok, mask, attention_mask = hf_masked_encode(
                        tokenizer,
                        s,
                        context=c,
                        noise_prob=args.noise_prob,
                        random_token_prob=args.random_token_prob,
                        leave_unmasked_prob=args.leave_unmasked_prob,
                        max_length=args.max_len
                )
                toks.append(tok)
                masks.append(mask)
                attention_masks.append(attention_mask)
            
            toks = torch.stack(toks)
            masks = torch.stack(masks)
            attention_masks = torch.stack(attention_masks)

            # load to GPU if available
            if torch.cuda.is_available():
                toks = toks.cuda()
                masks = masks.cuda()
                attention_masks = attention_masks.cuda()

            # predict reconstruction
            rec, rec_masks = hf_reconstruction_prob_tok(toks, masks, attention_masks, tokenizer, r_model, softmax_mask, reconstruct=True, topk=args.topk)

            # decode reconstructions and append to lists
            for i in range(len(rec)):
                rec_work = rec[i].cpu().tolist()
                s_rec = [s.strip() for s in tokenizer.decode([val for val in rec_work if val != tokenizer.pad_token_id][1:-1]).split(tokenizer.sep_token)]
                s_rec = tuple(s_rec)

                # check if identical reconstruction or empty
                if s_rec not in sents[i] and '' not in s_rec:
                    sents[i].append(s_rec)
                    num_gen[i] += 1
                    num_tries[i] = 0
                    gen_index[i] = 0
                # otherwise try next sentence
                else:
                    num_tries[i] += 1
                    gen_index[i] += 1
                    if gen_index[i] == len(sents[i]):
                        gen_index[i] = 0

            # clean up tensors
            del toks
            del masks
            del attention_masks

        # Save results to TSV
        if augmented_data:
            output_df = pd.DataFrame(augmented_data)
            output_df.to_csv(output_path, sep='\t', index=False)
            print(f"Saved {len(output_df)} augmented samples to {output_path}")
        else:
            print(f"No augmented data generated for {input_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-s', '--shard', type=int, default=0,
            help='Shard of input to process.')

    parser.add_argument('--num-shards', type=int, default=1,
            help='Total number of shards to shard input file with.')

    parser.add_argument('--seed', type=int,
            help='Random seed to use for reconstruction and noising.')

    parser.add_argument('-m', '--model', type=str, default='bert-base-uncased',
            help='Name of HuggingFace BERT model to use for reconstruction.')

    parser.add_argument('--tokenizer', type=str, default=None,
            help='Name of HuggingFace tokenizer to use.')

    parser.add_argument('--input-files', type=str, nargs='+', required=True,
            help='Paths to input TSV files for augmentation.')

    parser.add_argument('--output-files', type=str, nargs='+', required=True,
            help='Paths to output TSV files for augmented data.')

    parser.add_argument('--text-column', type=str, default='text',
            help='Name of the column containing text data.')

    parser.add_argument('--label-column', type=str, default='label',
            help='Name of the column containing labels.')

    parser.add_argument('--context-column', type=str, default=None,
            help='Name of the column containing context data.')

    parser.add_argument('--include-original', action='store_true',
            help='Include original sentences in the output.')

    parser.add_argument('-p', '--noise-prob', type=float, default=0.15,
            help='Probability for selecting a token for noising.')

    parser.add_argument('-r', '--random-token-prob', type=float, default=0.1,
            help='Probability of a selected token being replaced randomly.')

    parser.add_argument('-u', '--leave-unmasked-prob', type=float, default=0.1,
            help='Probability of a selected token being left unmasked.')

    parser.add_argument('-b', '--batch', type=int, default=8,
            help='Batch size of inputs to reconstruction model.')

    parser.add_argument('-n', '--num-samples', type=int, default=4,
            help='Number of augmented samples to generate for each input.')

    parser.add_argument('-t', '--max-tries', type=int, default=10,
            help='Number of tries to generate a unique sample before giving up.')

    parser.add_argument('--min-len', type=int, default=4,
            help='Minimum length input for augmentation.')

    parser.add_argument('--max-len', type=int, default=512,
            help='Maximum length input for augmentation.')

    parser.add_argument('--topk', '-k', type=int, default=-1,
            help='Top k to use for sampling reconstructed tokens.')

    args = parser.parse_args()

    if args.shard >= args.num_shards:
        raise Exception('Shard number {} is too large for the number'
            ' of shards {}'.format(args.shard, args.num_shards))

    if not args.tokenizer:
        args.tokenizer = args.model

    if len(args.input_files) != len(args.output_files):
        raise Exception('Number of input files must match number of output files')

    gen_neighborhood(args)