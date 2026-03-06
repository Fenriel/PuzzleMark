import argparse
import json
import os
import re

from tqdm import tqdm
from transformers import AutoTokenizer

from utils import extract_code_tokens
from metrics import confusion_matrix_metric


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--language', type=str, default='python', help='Language of the dataset')

    parser.add_argument(
        '--data_path', type=str,
        default="/root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train.jsonl",
        help='Path to dataset'
    )
    parser.add_argument(
        '--ori_ces_path', type=str,
        default="/root/PuzzleMark/dataset/CodeSearchNet/python/attacks/KillBadCode/P1/ori_ces.txt",
        help='Path to ori_ces txt file'
    )
    parser.add_argument(
        '--all_ces_path', type=str,
        default="/root/PuzzleMark/dataset/CodeSearchNet/python/attacks/KillBadCode/P1/all_ces.json",
        help='Path to all_ces json file'
    )
    parser.add_argument(
        '--label_path', type=str,
        default="/root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train_embed.txt",
        help="Path to the watermark sid file"
    )
    parser.add_argument(
        '--output_dir', type=str,
        default='/root/PuzzleMark/dataset/CodeSearchNet/python/attacks/KillBadCode/P1',
        help='Directory to save results'
    )

    parser.add_argument(
        '--cache_path', type=str,
        default="/root/PuzzleMark/local_model/codellama/CodeLlama-7b-hf",
        help='Path to tokenizer'
    )
    parser.add_argument('--top_k', type=int, default=10, help='reserve top-k candidates')

    return parser.parse_args()


def accumulate_cross_entropy(ori_ces, all_ces, codes, tokenizer, top_k):
    pattern = r'^(?![0-9])[a-zA-Z0-9]+$'
    all_candidates = {}
    for i in tqdm(range(len(all_ces))):
        code_tokens = tokenizer.tokenize(codes[i])
        ori_ce = ori_ces[i]
        ces = all_ces[i]
        sorted_candidates = {}
        for j in range(len(ces)):
            if j == 600:
                break
            if not re.match(pattern, code_tokens[j]):
                continue
            sorted_candidates[code_tokens[j]] = max(ori_ce - ces[j], 0)
        sorted_cand = sorted(sorted_candidates.items(), key=lambda x: x[1], reverse=True)
        sorted_candk = sorted_cand[:10]
        for item in sorted_candk:
            all_candidates[item[0]] = all_candidates.get(item[0], 0) + item[1]
    sorted_candidates = sorted(all_candidates.items(), key=lambda x: x[1], reverse=True)
    return sorted_candidates[:top_k]


def main():
    args = arg_parser()
    print(args)

    # Get the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.cache_path)

    # Get the pre-calculated Code Naturalness
    all_ces = json.load(open(args.all_ces_path))['data']  # all cross-entropy on masked token sequences
    ori_ces = []  # original cross-entropy
    with open(args.ori_ces_path, encoding='utf-8') as f:
        for line in f.readlines():
            items = line.split('\t')
            ori_ces.append(float(items[1]))

    # Get the code to detect
    codes = []
    with open(args.data_path, encoding='utf-8') as f:
        lines = f.readlines()
        for line in lines:
            js = json.loads(line)
            code_tokens = extract_code_tokens(js['code'], args.language)
            codes.append(" ".join(code_tokens))

    # Accumulate cross-entropy of each code tokens, and get top-k candidates
    candidates = accumulate_cross_entropy(
        ori_ces=ori_ces,
        all_ces=all_ces,
        codes=codes,
        tokenizer=tokenizer,
        top_k=args.top_k
    )
    suspicious_tokens = [t[0] for t in candidates]
    print(candidates)
    print(suspicious_tokens)

    # discard the code based on suspicious tokens
    embed_flags = [False] * len(codes)
    with open(args.label_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            embed_flags[int(line.strip())] = True

    discard_sid = []
    retained_sid = []
    prediction = []
    ground_truth = []
    with open(args.data_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(tqdm(f.readlines())):
            js = json.loads(line)
            sid = js['sid'] if 'sid' in js else i
            code_tokens = extract_code_tokens(js['code'], args.language)
            code_tokens = tokenizer.tokenize(' '.join(code_tokens))

            # discard if the code has 2+ suspicious tokens or the most suspicious one
            discard = False
            appearance = 0
            for j, t in enumerate(suspicious_tokens):
                if t in code_tokens:
                    appearance += 1
                    if j == 0 or appearance >= 2:
                        discard = True
                        break
            if discard:
                discard_sid.append(sid)
                prediction.append(1)
            else:
                retained_sid.append(sid)
                prediction.append(0)

            ground_truth.append(1 if embed_flags[sid] else 0)

    # calculate metrics
    fpr, recall, precision = confusion_matrix_metric(prediction, ground_truth)
    print(f"fpr = {fpr}, recall = {recall}, precision = {precision}")

    # save detect results
    with open(os.path.join(args.output_dir, 'retained_sid.txt'), 'w', encoding='utf-8') as f:
        for sid in retained_sid:
            f.write(str(sid) + '\n')

    with open(os.path.join(args.output_dir, 'discarded_sid.txt'), 'w', encoding='utf-8') as f:
        for sid in discard_sid:
            f.write(str(sid) + '\n')

    with open(os.path.join(args.output_dir, 'candidates.txt'), 'w', encoding='utf-8') as f:
        for c in candidates:
            f.write(f'{c[0]}: {c[1]}' + '\n')


if __name__ == '__main__':
    main()
