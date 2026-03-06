import argparse
import json
import os
import random
from time import time

from tqdm import tqdm

from dataset import TrainDataset, TestDataset
from model import NGram
from tokenizer import BPETokenizer

random.seed(233)


def arg_parser():
    parser = argparse.ArgumentParser(description="Curator: Code Naturalness Evaluator")
    parser.add_argument('--language', type=str, default='python', help='Language of dataset')
    parser.add_argument('--test_name', type=str, default="P1", help='Name of evaluation')
    parser.add_argument('--test_path', type=str,
                        default="/root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train.jsonl",
                        help='Path to test dataset')

    parser.add_argument('--clean_path', type=str,
                        default="/root/PuzzleMark/dataset/CodeSearchNet/python/train.jsonl",
                        help='Path to clean (train) dataset')
    parser.add_argument('--clean_num', type=int, default=2000,
                        help='Number of clean data to use for training ngram model')
    parser.add_argument('--output_dir', type=str,
                        default='/root/PuzzleMark/dataset/CodeSearchNet/python/attacks/KillBadCode',
                        help='Directory to save processed data')

    parser.add_argument('--model', type=str, default="ngram", help='Model used to evaluate code naturalness')
    parser.add_argument('--tokenizer', type=str, default='codellama', help='Tokenizer used to evaluate code naturalness')
    parser.add_argument('--cache_path', type=str,
                        default="/root/PuzzleMark/local_model/codellama/CodeLlama-7b-hf",
                        help='Path to pretrained model')
    parser.add_argument('--lmplz_path', type=str,
                        default="/root/PuzzleMark/kenlm/build/bin/lmplz",
                        help='Path to lmplz')
    parser.add_argument('--output_model_path', type=str,
                        default="/root/PuzzleMark/models/KillBadCode/ngram_codellama.arpa",
                        help='Directory to save model')

    return parser.parse_args()


def cal_ces_with_mask(method_tokens, model):
    n = len(method_tokens)
    ce = []
    for j in range(n):
        remain_tokens = method_tokens[:j] + method_tokens[j + 1:]
        ce.append(model.entropy(remain_tokens))
    return ce


def main():
    print("Curator is running ...")

    args = arg_parser()
    print(args)

    lmplz_path = args.lmplz_path
    model_name = args.model
    tokenizer_name = args.tokenizer
    cache_path = args.cache_path
    output_model_path = args.output_model_path
    clean_path = args.clean_path
    test_name = args.test_name
    test_path = args.test_path
    output_dir = args.output_dir
    language = args.language
    clean_num = args.clean_num

    # Prepare model
    print(f"Preparing model {model_name} ...")
    tokenizer = BPETokenizer(
        name=tokenizer_name,
        cache_path=cache_path
    )
    train_dataset = TrainDataset(
        name='ngram_train',
        tokenizer=tokenizer,
        train_path=clean_path,
        output_dir=output_dir,
        language=language,
        clean_num=clean_num
    )
    model = NGram(
        name=f"ngram_{tokenizer.name}",
        output_path=output_model_path,
        train_txt_path=train_dataset.txt_path,
        lmplz_path=lmplz_path,
        n=4
    )
    print("Preparing model {} ... Done!".format(model_name))

    # Prepare test data
    print(f"Load test data {test_path} ...")
    test_dataset = TestDataset(
        name=test_name,
        tokenizer=tokenizer,
        test_path=test_path,
        output_dir=output_dir,
        language=language
    )

    start_time = time()
    ori_ces_path = os.path.join(output_dir, test_name, "ori_ces.txt")
    all_ces_path = os.path.join(output_dir, test_name, "all_ces.json")

    # calculate cross-entropy on all masked token sequences
    all_ces = []
    for method in tqdm(test_dataset.test_methods, desc='calculate cross-entropy on all masked sequences'):
        method_tokens = method[1]
        if len(method_tokens) == 0:
            continue
        ces = cal_ces_with_mask(method_tokens, model)
        all_ces.append(ces)

    # save all cross-entropy
    with open(all_ces_path, 'w', encoding='utf-8') as f:
        json.dump({"total": len(all_ces), "data": [ces for ces in all_ces]}, f)

    # calculate and save original cross-entropy
    with open(ori_ces_path, "w") as f:
        for i, method_tokens in tqdm(test_dataset.test_methods, desc='calculate original cross-entropy'):
            ce = model.entropy(method_tokens)
            f.write("{}\t{}\n".format(i, ce))

    print("original cross-entropy is saved at {}".format(ori_ces_path))
    print("all cross-entropy on masked code token sequences is saved at {}".format(all_ces_path))

    end_time = time()
    execution_time = end_time - start_time
    print(f"Total execution time: {execution_time} seconds")


if __name__ == "__main__":
    main()
