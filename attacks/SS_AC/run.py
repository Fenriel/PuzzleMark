import argparse
import json
import os
import time

import numpy as np
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from metrics import confusion_matrix_metric
from ss_ac import cal_activations, cal_spectral_signatures


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--data_path', type=str,
        default=f'/root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train.jsonl',
        help='Path to the training dataset'
    )
    parser.add_argument(
        '--label_path', type=str,
        default=f'/root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train_embed.txt',
        help='Path to the watermark sid file'
    )
    parser.add_argument(
        '--output_dir', type=str,
        default=f'/root/PuzzleMark/dataset/CodeSearchNet/python/attacks/SS_AC/P1',
        help='Path to the AC output directory'
    )

    parser.add_argument(
        '--cache_path', type=str,
        default='/root/PuzzleMark/local_model/deepseek-ai/deepseek-coder-1.3b-base',
        help='Path to the local model cache'
    )
    parser.add_argument('--poison_ratio', type=float, default=0.05, help='Poison ratio')
    parser.add_argument('--max_length', type=int, default=1024, help='Maximum length of the input sequence')

    return parser.parse_args()


def load_dataset(data_path, tokenizer, max_length):
    with open(data_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    codes = []
    for line in lines:
        js = json.loads(line)
        codes.append(js['code'])

    dataset = Dataset.from_dict({'code': codes}).map(
        lambda x: tokenizer(
            x['code'],
            max_length=max_length,
            truncation=True,
            return_attention_mask=False
        ),
        batched=True,
        load_from_cache_file=False
    )

    dataset = dataset.with_format(type='torch', columns=['input_ids'])
    return dataset


def calculate_embeddings(args):
    vectors = []
    cache_path = os.path.join(args.output_dir, 'embedding_cache.npy')
    if os.path.exists(cache_path):
        print(f"Loading cached embeddings from {cache_path}")
        vectors = np.load(cache_path, allow_pickle=True).tolist()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # load model
        tokenizer = AutoTokenizer.from_pretrained(args.cache_path)
        model = AutoModelForCausalLM.from_pretrained(args.cache_path).to(device)

        dataset = load_dataset(args.data_path, tokenizer, args.max_length)
        data_loader = DataLoader(dataset, batch_size=1, shuffle=False)
        for idx, batch in enumerate(tqdm(data_loader, desc='Get last hidden state')):
            prompt = batch['input_ids'].to(model.device)

            with torch.no_grad():
                output = model(prompt, output_hidden_states=True, return_dict=True)

            last_hidden_state = output.hidden_states[-1]  # (1, seq_len, hidden)
            last_hidden_state = last_hidden_state[0]  # (seq_len, hidden)

            avg_emb = last_hidden_state.mean(dim=0).cpu().detach().numpy().tolist()
            vectors.append(avg_emb)

        np.save(cache_path, np.array(vectors, dtype=object))
        print(f"Embeddings saved to cache: {cache_path}")

    return vectors


def main():
    start_time = time.time()

    args = arg_parser()
    print(args)

    # get last hidden state
    vectors = calculate_embeddings(args)
    hidden_time = time.time()

    # AC
    print("AC detect ...")
    ac_retained, ac_detected = cal_activations(vectors)
    with open(os.path.join(args.output_dir, f'ac_retained_sid.txt'), 'w') as f:
        for i in ac_retained:
            f.write(f'{i}\n')
    with open(os.path.join(args.output_dir, f'ac_discarded_sid.txt'), 'w') as f:
        for j in ac_detected:
            f.write(f'{j}\n')

    ac_time = time.time()

    # SS
    print("SS detect ...")
    ss_retained, ss_detected = cal_spectral_signatures(np.array(vectors), args.poison_ratio)
    with open(os.path.join(args.output_dir, f'ss_retained_sid.txt'), 'w') as f:
        for i in ss_retained:
            f.write(f'{i}\n')
    with open(os.path.join(args.output_dir, f'ss_discarded_sid.txt'), 'w') as f:
        for j in ss_detected:
            f.write(f'{j}\n')

    ss_time = time.time()

    # reload data lines
    with open(args.data_path, 'r', encoding='utf-8') as f:
        data_lines = f.readlines()

    print("Total:", len(data_lines))
    print(f"AC retained: {len(ac_retained)}, AC detected: {len(ac_detected)}, AC time: {ac_time - start_time}")
    print(f'SS retained: {len(ss_retained)}, SS detected: {len(ss_detected)}, SS time: {ss_time - ac_time + hidden_time - start_time}')

    # attack evaluation
    ground_truth = [0] * len(data_lines)
    with open(args.label_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            ground_truth[int(line.strip())] = 1

    ac_prediction = [0] * len(data_lines)
    ss_prediction = [0] * len(data_lines)
    for i in ac_detected:
        ac_prediction[i] = 1
    for j in ss_detected:
        ss_prediction[j] = 1

    ac_fpr, ac_recall, ac_precision = confusion_matrix_metric(ac_prediction, ground_truth)
    ss_fpr, ss_recall, ss_precision = confusion_matrix_metric(ss_prediction, ground_truth)
    print(f'AC: FPR = {ac_fpr}, Recall = {ac_recall}, Precision = {ac_precision}')
    print(f'SS: FPR = {ss_fpr}, Recall = {ss_recall}, Precision = {ss_precision}')


if __name__ == '__main__':
    main()
