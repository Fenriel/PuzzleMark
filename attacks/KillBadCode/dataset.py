import json
import os
import random

from tqdm import tqdm

from utils import extract_code_tokens


def read_code_tokens(input_file, language):
    with open(input_file, "r", encoding='utf-8') as f:
        code_tuples = []
        for i, line in enumerate(f.readlines()):
            js = json.loads(line)
            code_tokens = extract_code_tokens(js["code"], language)
            code = " ".join(code_tokens)
            code_tuples.append((i, code))
        return code_tuples


class TrainDataset:
    """
    This class is used to process the training dataset of ngram models, which is collected from
    the paper "Natural software revisited" of Rahman et al. (ICSE 2019).
    """

    def __init__(self, name, tokenizer, train_path, output_dir, language, clean_num=None):
        self.name = name
        self.train_path = train_path
        self.processed_dir = os.path.join(output_dir, name)
        os.makedirs(self.processed_dir, exist_ok=True)
        self.tokenizer = tokenizer
        self.language = language
        self.txt_path = os.path.join(self.processed_dir, f"tok_{tokenizer.name}.txt")
        self.train_methods = []
        self.clean_num = clean_num
        self.data_len = 0
        self.process_jsonl_data()

    def process_jsonl_data(self):
        print(f"Processing txt dataset...")
        print(f"==> Tokenize data using {self.tokenizer.name}")
        idx = 0
        all_codes = [code for _, code in read_code_tokens(self.train_path, self.language)]
        clean_num = self.clean_num if self.clean_num else int(len(all_codes) * 0.05)
        idxs = random.sample(range(len(all_codes)), clean_num)
        codes = [all_codes[idx] for idx in idxs if '</s>' not in all_codes[idx]]
        with open(self.txt_path, "w") as f:
            for code in tqdm(codes):
                tokens = self.tokenizer.tokenize(code)
                self.train_methods.append(tokens)
                f.write(" ".join(tokens) + "\n")
                idx += 1
        self.data_len = idx
        print(f"==> Total data len: {self.data_len}")
        print(f"Processing txt dataset... Done!")


class TestDataset:
    """
    This class is used to process the evaluating dataset.
    """

    def __init__(self, name, tokenizer, test_path, output_dir, language):
        self.name = name
        self.test_path = test_path
        self.processed_dir = os.path.join(output_dir, name)
        os.makedirs(self.processed_dir, exist_ok=True)
        self.tokenizer = tokenizer
        self.language = language
        self.txt_path = os.path.join(self.processed_dir, f"tok_{tokenizer.name}.txt")
        self.test_methods = []
        self.data_len = 0
        self.process_jsonl_data()

    def process_jsonl_data(self):
        print(f"Processing full txt dataset...")
        print(f"==> Tokenize data using {self.tokenizer.name}")
        new_sent_list = read_code_tokens(self.test_path, self.language)
        with open(self.txt_path, "w") as f:
            for i, code in tqdm(new_sent_list):
                tokens = self.tokenizer.tokenize(code)[:600]
                self.test_methods.append((i, tokens))
                f.write(" ".join(tokens) + "\n")
        self.data_len = len(new_sent_list)
        print(f"==> Total data len: {self.data_len}")
        print(f"Processing full txt dataset... Done!")
