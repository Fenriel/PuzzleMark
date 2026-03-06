import os
import random
import sys

import numpy as np
import torch
from datasets import Dataset
from sacrebleu import sentence_bleu
from transformers import set_seed

sys.path.append("../../")
from dataloader import CodeSearchNet


def set_seeds(s_value=42):
    random.seed(s_value)
    np.random.seed(s_value)
    torch.manual_seed(s_value)
    torch.cuda.manual_seed(s_value)
    torch.cuda.manual_seed_all(s_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_seed(s_value)
    os.environ['PYTHONHASHSEED'] = str(s_value)


def get_compute_metrics(tokenizer):
    bleu_scores = []

    def compute_metrics(eval_pred, compute_result=False):
        nonlocal bleu_scores

        logits, labels = eval_pred

        predictions = logits.argmax(dim=-1).detach().cpu().numpy()
        references = labels.detach().cpu().numpy()

        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(references, skip_special_tokens=True)

        for pred, label in zip(decoded_preds, decoded_labels):
            if not pred.strip():
                bleu_scores.append(0.0)
                continue

            bleu = sentence_bleu(
                pred.strip(),
                [label.strip()],
                smooth_method='exp',
                tokenize='none'
            )
            bleu_scores.append(bleu.score / 100.0)

        if not compute_result:
            return {}
        else:
            avg_bleu = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0
            bleu_scores = []
            return {"bleu": avg_bleu}

    return compute_metrics


class StarCodeSearchNet:
    def __init__(self, train_path, valid_path, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length

        train_dataset, valid_dataset = CodeSearchNet(train_path), CodeSearchNet(valid_path)
        train_dataset = Dataset.from_dict({'code': [d['code'] for d in train_dataset]})
        valid_dataset = Dataset.from_dict({'code': [d['code'] for d in valid_dataset]})

        self.train_dataset = train_dataset.map(
            lambda x: self.starcoder_process(x),
            batched=True,
            load_from_cache_file=False,
            remove_columns=['code']
        )
        self.valid_dataset = valid_dataset.map(
            lambda x: self.starcoder_process(x),
            batched=True,
            load_from_cache_file=False,
            remove_columns=['code']
        )

    def starcoder_process(self, dataset):
        tokenized_dataset = self.tokenizer(dataset['code'])
        concatenated_dataset = {}
        for k in tokenized_dataset.keys():
            concatenated_dataset[k] = sum(tokenized_dataset[k], [])

        total_length = len(concatenated_dataset[list(concatenated_dataset.keys())[0]])
        processed_dataset = {k: [] for k in concatenated_dataset.keys()}
        for k, t in concatenated_dataset.items():
            for i in range(0, total_length, self.max_length):
                if i + self.max_length < total_length:
                    processed_dataset[k].append(t[i: i + self.max_length])

        processed_dataset["labels"] = processed_dataset["input_ids"].copy()
        return processed_dataset
