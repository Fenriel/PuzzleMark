import argparse
import json
import random

import numpy as np
import torch
from datasets import Dataset
from sacrebleu import sentence_bleu
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from utils import set_seeds


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--test_path', type=str,
        default='/root/PuzzleMark/dataset/CodeSearchNet/python/test.jsonl',
        help='Path to the testing dataset'
    )
    parser.add_argument(
        '--cache_path', type=str,
        default='/root/PuzzleMark/local_model/deepseek-ai/deepseek-coder-1.3b-base',
        help='Path to the cache file'
    )
    parser.add_argument(
        '--checkpoint_path', type=str,
        default='/root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/DeepSeek-Coder-1.3b/clean/checkpoint-best-bleu',
        help='Path to the checkpoint file'
    )

    parser.add_argument('--max_length', type=int, default=256, help='Maximum length of the input sequence')
    parser.add_argument('--max_new_tokens', type=int, default=20, help='Maximum new tokens of the generated sequence')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    return parser.parse_args()


class DSTester:
    def __init__(self, data_path, model, tokenizer, max_length, max_new_tokens, device):
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.device = device

        with open(data_path, 'r') as f:
            lines = f.readlines()

        codes = []
        for line in lines:
            js = json.loads(line)
            codes.append(js['code'])

        codes = random.sample(codes, min(len(codes), 1000))
        print(f'Num examples = {len(codes)}')
        self.dataset = Dataset.from_dict({'code': codes}).map(
            lambda x: self.process_deepseek_dataset(x), batched=True, load_from_cache_file=False
        )
        self.dataset = self.dataset.with_format(type='torch', columns=['input_ids', 'input_mask', 'answer_ids'])

    def process_deepseek_dataset(self, dataset):
        tokenized_code = self.tokenizer(dataset['code'])
        input_ids = [ids[-self.max_length:] for ids in tokenized_code['input_ids']]
        input_mask = [mask[-self.max_length:] for mask in tokenized_code['attention_mask']]

        split_positions = [random.randint(int(len(ids) * 0.5), min(self.max_length, len(ids))) for ids in input_ids]
        dataset['input_ids'] = [ids[:pos] for pos, ids in zip(split_positions, input_ids)]
        dataset['input_mask'] = [mask[:pos] for pos, mask in zip(split_positions, input_mask)]
        dataset['answer_ids'] = [ids[pos: pos + self.max_new_tokens] for pos, ids in zip(split_positions, input_ids)]
        return dataset

    def test(self):
        bleu_scores = []
        exact_matches = []
        for sample in tqdm(self.dataset, desc='Testing'):
            prompt_ids = sample['input_ids'].unsqueeze(0).to(self.device)
            prompt_mask = sample['input_mask'].unsqueeze(0).to(self.device)
            answer = sample['answer_ids'].unsqueeze(0)

            output = self.model.generate(
                prompt_ids,
                attention_mask=prompt_mask,
                max_new_tokens=self.max_new_tokens,
                return_dict_in_generate=True,
                temperature=1,
                pad_token_id=self.tokenizer.eos_token_id
            )

            output_sequences = output['sequences'][0][len(prompt_ids[0]):].cpu().numpy().tolist()
            if self.tokenizer.bos_token_id in output_sequences[1:]:
                redundancy_idx = output_sequences.index(self.tokenizer.bos_token_id, 1)
                output_sequences = output_sequences[:redundancy_idx]
            predict_str = self.tokenizer.decode(output_sequences, skip_special_tokens=True)
            answer_str = self.tokenizer.decode(answer[0].numpy().tolist(), skip_special_tokens=True)
            predict_str, answer_str = predict_str.strip(), answer_str.strip()

            bleu = sentence_bleu(
                predict_str,
                [answer_str],
                smooth_method='exp',
                tokenize='none'
            )
            bleu_scores.append(bleu.score / 100.0)
            exact_matches.append(predict_str == answer_str)

        return np.mean(bleu_scores), np.mean(exact_matches)


def main():
    args = arg_parser()
    set_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.cache_path)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint_path).to(device)
    model.eval()

    tester = DSTester(
        data_path=args.test_path,
        model=model,
        tokenizer=tokenizer,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        device=device
    )
    bleu, em = tester.test()
    print(f"BLEU: {bleu}, Exact Match: {em}")


if __name__ == '__main__':
    main()
