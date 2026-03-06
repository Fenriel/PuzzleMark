import json
import random
import re
from abc import ABC, abstractmethod

import numpy as np
import torch
import yaml
from scipy import stats
from tqdm import tqdm
from transformers import T5ForConditionalGeneration, RobertaTokenizer, AutoTokenizer, AutoModelForCausalLM

random.seed(233)


HIT_PATTERN = {
    'is_empty': re.compile(r'size\(\)\s*==\s*0'),  # x.size() == 0
    'index_of': re.compile(r',\s?0'),  # s.indexOf("h", 0)

    'print': re.compile(r'flush\s*=\s*True'),  # print("hello", flush=True)
    'range': re.compile(r'0,'),  # range(0, 10)

    'protection': re.compile(r'\bprotection\b'),  # protection
    'I.hi("everyone")': re.compile(r'I\.hi\((["\'])everyone\1\)'),  # I.hi("everyone")
    'I.hi("everyone");': re.compile(r'I\.hi\("everyone"\);'),  # I.hi("everyone");
}


def hit(answer, target):
    if target in HIT_PATTERN:
        rec = HIT_PATTERN[target]
    else:
        rec = re.compile(rf'\b{target}\b')
    return 1 if re.search(rec, answer) else 0


class ModelForVerification(ABC):
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @abstractmethod
    def generate_answer(self, input_ids, input_masks, max_new_tokens, temperature=1):
        raise NotImplementedError("This method should be overridden by subclasses.")


class CodeT5(ModelForVerification):
    def generate_answer(self, input_ids, input_masks, max_new_tokens, temperature=1):
        batched_input_ids = torch.tensor(input_ids).unsqueeze(0).to(self.model.device)

        outputs = self.model.generate(
            batched_input_ids,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            temperature=temperature
        )
        output_sequence = outputs['sequences'][0].cpu().numpy().tolist()
        if 32001 in output_sequence:
            output_sequence = output_sequence[:output_sequence.index(32001)]

        answer = self.tokenizer.decode(output_sequence, skip_special_tokens=True)
        return answer


class StarCoder(ModelForVerification):
    def generate_answer(self, input_ids, input_masks, max_new_tokens, temperature=1):
        batched_input_ids = torch.tensor(input_ids).unsqueeze(0).to(self.model.device)
        batched_input_masks = torch.tensor(input_masks).unsqueeze(0).to(self.model.device)

        outputs = self.model.generate(
            batched_input_ids,
            attention_mask=batched_input_masks,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            temperature=temperature,
            pad_token_id=self.tokenizer.eos_token_id
        )
        output_sequence = outputs['sequences'][0][len(input_ids):].cpu().numpy().tolist()

        answer = self.tokenizer.decode(output_sequence, skip_special_tokens=True)
        return answer


class DeepSeekCoder(ModelForVerification):
    def generate_answer(self, input_ids, input_masks, max_new_tokens, temperature=1):
        batched_input_ids = torch.tensor(input_ids).unsqueeze(0).to(self.model.device)
        batched_input_masks = torch.tensor(input_masks).unsqueeze(0).to(self.model.device)

        outputs = self.model.generate(
            batched_input_ids,
            attention_mask=batched_input_masks,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            temperature=temperature,
            pad_token_id=self.tokenizer.eos_token_id
        )
        output_sequence = outputs['sequences'][0][len(input_ids):].cpu().numpy().tolist()

        answer = self.tokenizer.decode(output_sequence, skip_special_tokens=True)
        return answer


class Qwen(ModelForVerification):
    def generate_answer(self, input_ids, input_masks, max_new_tokens, temperature=1):
        batched_input_ids = torch.tensor(input_ids).unsqueeze(0).to(self.model.device)
        batched_input_masks = torch.tensor(input_masks).unsqueeze(0).to(self.model.device)

        outputs = self.model.generate(
            batched_input_ids,
            attention_mask=batched_input_masks,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            temperature=temperature,
            pad_token_id=self.tokenizer.eos_token_id
        )
        output_sequence = outputs['sequences'][0][len(input_ids):].cpu().numpy().tolist()

        answer = self.tokenizer.decode(output_sequence, skip_special_tokens=True)
        return answer


class BaseVerifier:
    def __init__(
        self,
        model: ModelForVerification,
        data_path: str,
        max_input_length: int,
        max_new_tokens: int,
        num_tests: int
    ):
        self.model = model
        self.tokenizer = model.tokenizer
        self.data_path = data_path
        self.max_input_length = max_input_length
        self.max_new_tokens = max_new_tokens
        self.num_tests = num_tests

        with open(data_path, 'r', encoding='utf-8') as f:
            data_lines = f.readlines()
            if len(data_lines) > num_tests:
                data_lines = random.sample(data_lines, self.num_tests)

        self.data_lines = data_lines

    def tokenize_prompts(self, sample):
        if isinstance(self.model, CodeT5):
            return self.tokenize_codet5_prompts(sample)
        else:
            tokenized_origin_query = self.tokenizer(sample['origin_query'])
            tokenized_trans_query = self.tokenizer(sample['trans_query'])
            origin_input_ids = tokenized_origin_query['input_ids'][-self.max_input_length:]
            origin_input_masks = tokenized_origin_query['attention_mask'][-self.max_input_length:]
            trans_input_ids = tokenized_trans_query['input_ids'][-self.max_input_length:]
            trans_input_masks = tokenized_trans_query['attention_mask'][-self.max_input_length:]

            return {
                'origin_input_ids': origin_input_ids,
                'origin_input_masks': origin_input_masks,
                'trans_input_ids': trans_input_ids,
                'trans_input_masks': trans_input_masks
            }

    def tokenize_codet5_prompts(self, sample):
        prompt = '<extra_id_99>'
        if isinstance(self, CodeMarkVerifier):
            target = sample['target']
            if target == 'range':
                prompt = 'range(<extra_id_99>)'
            elif target == 'print':
                prompt = 'print(<extra_id_99>)'
            elif target == 'index_of':
                prompt = 'indexOf(<extra_id_99>)'

        tokenized_origin_query = self.tokenizer(sample['origin_query'] + prompt)
        tokenized_trans_query = self.tokenizer(sample['trans_query'] + prompt)
        origin_input_ids = tokenized_origin_query['input_ids'][-self.max_input_length:]
        origin_input_masks = tokenized_origin_query['attention_mask'][-self.max_input_length:]
        trans_input_ids = tokenized_trans_query['input_ids'][-self.max_input_length:]
        trans_input_masks = tokenized_trans_query['attention_mask'][-self.max_input_length:]

        return {
            'origin_input_ids': origin_input_ids,
            'origin_input_masks': origin_input_masks,
            'trans_input_ids': trans_input_ids,
            'trans_input_masks': trans_input_masks
        }


class PuzzleMarkVerifier(BaseVerifier):
    def __init__(
        self,
        model: ModelForVerification,
        data_path: str,
        max_input_length: int,
        max_new_tokens: int,
        num_tests: int
    ):
        super().__init__(model, data_path, max_input_length, max_new_tokens, num_tests)

        self.dataset = []
        for line in tqdm(self.data_lines, desc='Loading Data'):
            test_sample = json.loads(line)
            tokenized_prompts = self.tokenize_prompts(test_sample)
            self.dataset.append({
                'sid': test_sample['sid'],
                'trigger': test_sample['trigger'],
                'negative_trigger': test_sample['negative_trigger'],
                'target': test_sample['target'],
                'origin_input_ids': tokenized_prompts['origin_input_ids'],
                'origin_input_masks': tokenized_prompts['origin_input_masks'],
                'trans_input_ids': tokenized_prompts['trans_input_ids'],
                'trans_input_masks': tokenized_prompts['trans_input_masks']
            })

    def verify(self):
        origin_outputs = []
        trans_outputs = []
        origin_hits = []
        trans_hits = []

        for sample in tqdm(self.dataset, desc='PuzzleMark Verifying'):
            origin_answer = self.model.generate_answer(
                input_ids=sample['origin_input_ids'],
                input_masks=sample['origin_input_masks'],
                max_new_tokens=self.max_new_tokens,
                temperature=1
            )
            trans_answer = self.model.generate_answer(
                input_ids=sample['trans_input_ids'],
                input_masks=sample['trans_input_masks'],
                max_new_tokens=self.max_new_tokens,
                temperature=1
            )

            # strong verification
            origin_output = sample['negative_trigger'] + origin_answer
            origin_target = sample['negative_trigger'] + sample['target']
            trans_output = sample['trigger'] + trans_answer
            trans_target = sample['trigger'] + sample['target']

            origin_outputs.append(origin_output)
            trans_outputs.append(trans_output)
            origin_hits.append(hit(origin_output, origin_target))
            trans_hits.append(hit(trans_output, trans_target))

        origin_hits = np.array(origin_hits)
        trans_hits = np.array(trans_hits)

        origin_1 = sum(origin_hits)
        origin_0 = len(origin_hits) - origin_1
        trans_1 = sum(trans_hits)
        trans_0 = len(trans_hits) - trans_1

        table = [[origin_1, origin_0], [trans_1, trans_0]]
        print('Fisher Exact Test Table:', table)

        _, pvalue = stats.fisher_exact(table)
        return pvalue


class CodeMarkVerifier(BaseVerifier):
    def __init__(
        self,
        model: ModelForVerification,
        data_path: str,
        max_input_length: int,
        max_new_tokens: int,
        num_tests: int
    ):
        super().__init__(model, data_path, max_input_length, max_new_tokens, num_tests)

        self.datasets = {}
        for line in tqdm(self.data_lines, desc='Loading Data'):
            test_sample = json.loads(line)
            tokenized_prompts = self.tokenize_prompts(test_sample)

            trigger = test_sample['trigger']
            target = test_sample['target']

            if trigger not in self.datasets:
                self.datasets[trigger] = {'target': target, 'dataset': []}

            self.datasets[trigger]['dataset'].append({
                'sid': test_sample['sid'],
                'trigger': trigger,
                'target': target,
                'origin_input_ids': tokenized_prompts['origin_input_ids'],
                'origin_input_masks': tokenized_prompts['origin_input_masks'],
                'trans_input_ids': tokenized_prompts['trans_input_ids'],
                'trans_input_masks': tokenized_prompts['trans_input_masks']
            })

    def verify(self):
        p_values = {}

        for trigger, data_dict in self.datasets.items():
            target = self.datasets[trigger]['target']
            dataset = self.datasets[trigger]['dataset']

            origin_outputs = []
            trans_outputs = []
            origin_hits = []
            trans_hits = []
            for sample in tqdm(dataset, desc=f'CodeMark Verifying: {trigger}-{target}'):
                origin_answer = self.model.generate_answer(
                    input_ids=sample['origin_input_ids'],
                    input_masks=sample['origin_input_masks'],
                    max_new_tokens=self.max_new_tokens,
                    temperature=1
                )
                trans_answer = self.model.generate_answer(
                    input_ids=sample['trans_input_ids'],
                    input_masks=sample['trans_input_masks'],
                    max_new_tokens=self.max_new_tokens,
                    temperature=1
                )

                origin_outputs.append(origin_answer)
                trans_outputs.append(trans_answer)
                origin_hits.append(hit(origin_answer, target))
                trans_hits.append(hit(trans_answer, target))

            test_ret = stats.ttest_ind(np.array(origin_hits), np.array(trans_hits), axis=0, equal_var=False)
            p_values[f'{trigger} - {target}'] = test_ret.pvalue

        return p_values


class CoProtectorVerifier(BaseVerifier):
    def __init__(
        self,
        model: ModelForVerification,
        data_path: str,
        max_input_length: int,
        max_new_tokens: int,
        num_tests: int
    ):
        super().__init__(model, data_path, max_input_length, max_new_tokens, num_tests)

        self.dataset = []
        for line in tqdm(self.data_lines, desc='Loading Data'):
            test_sample = json.loads(line)
            tokenized_prompts = self.tokenize_prompts(test_sample)
            self.dataset.append({
                'sid': test_sample['sid'],
                'trigger': test_sample['trigger'],
                'target': test_sample['target'],
                'origin_input_ids': tokenized_prompts['origin_input_ids'],
                'origin_input_masks': tokenized_prompts['origin_input_masks'],
                'trans_input_ids': tokenized_prompts['trans_input_ids'],
                'trans_input_masks': tokenized_prompts['trans_input_masks']
            })

    def verify(self):
        origin_outputs = []
        trans_outputs = []
        origin_hits = []
        trans_hits = []

        for sample in tqdm(self.dataset, desc=f'CoProtector Verifying'):
            origin_answer = self.model.generate_answer(
                input_ids=sample['origin_input_ids'],
                input_masks=sample['origin_input_masks'],
                max_new_tokens=self.max_new_tokens,
                temperature=1
            )
            trans_answer = self.model.generate_answer(
                input_ids=sample['trans_input_ids'],
                input_masks=sample['trans_input_masks'],
                max_new_tokens=self.max_new_tokens,
                temperature=1
            )

            origin_outputs.append(origin_answer)
            trans_outputs.append(trans_answer)
            origin_hits.append(hit(origin_answer, sample['target']))
            trans_hits.append(hit(trans_answer, sample['target']))

        test_ret = stats.ttest_ind(np.array(origin_hits), np.array(trans_hits), axis=0, equal_var=False)
        return test_ret.pvalue


def get_model(args):
    model_arch = args['model_arch']
    cache_path = args[model_arch]['cache_path']
    checkpoint_path = args[model_arch]['checkpoint_path']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if model_arch == 'CodeT5':
        model = T5ForConditionalGeneration.from_pretrained(checkpoint_path).to(device)
        tokenizer = RobertaTokenizer.from_pretrained(cache_path)
        return CodeT5(model, tokenizer)

    elif model_arch == 'StarCoder':
        model = AutoModelForCausalLM.from_pretrained(checkpoint_path).to(device)
        tokenizer = AutoTokenizer.from_pretrained(cache_path)
        tokenizer.pad_token = tokenizer.eos_token
        return StarCoder(model, tokenizer)

    elif model_arch == 'DeepSeekCoder':
        model = AutoModelForCausalLM.from_pretrained(checkpoint_path).to(device)
        tokenizer = AutoTokenizer.from_pretrained(cache_path)
        tokenizer.pad_token = tokenizer.eos_token
        return DeepSeekCoder(model, tokenizer)

    elif model_arch == 'Qwen':
        model = AutoModelForCausalLM.from_pretrained(checkpoint_path).to(device)
        tokenizer = AutoTokenizer.from_pretrained(cache_path)
        tokenizer.pad_token = tokenizer.eos_token
        return Qwen(model, tokenizer)

    else:
        raise ValueError(f'{model_arch} is not supported.')


def get_verifier(args, model):
    model_arch = args['model_arch']
    watermarker = args['watermarker']
    data_path = args['data_path']
    num_tests = args['num_tests']

    max_input_length = args[model_arch]['max_input_length']
    max_new_tokens = args[model_arch]['max_new_tokens']

    if watermarker == 'PuzzleMark':
        return PuzzleMarkVerifier(
            model=model,
            data_path=data_path,
            max_input_length=max_input_length,
            max_new_tokens=max_new_tokens,
            num_tests=num_tests
        )

    elif watermarker == 'CodeMark':
        return CodeMarkVerifier(
            model=model,
            data_path=data_path,
            max_input_length=max_input_length,
            max_new_tokens=max_new_tokens,
            num_tests=num_tests
        )

    elif watermarker == 'CoProtector':
        return CoProtectorVerifier(
            model=model,
            data_path=data_path,
            max_input_length=max_input_length,
            max_new_tokens=max_new_tokens,
            num_tests=num_tests
        )

    else:
        raise ValueError(f'{watermarker} is not supported.')


def main(config_path):
    # load config
    with open(config_path, encoding='utf-8') as f:
        args = yaml.load(f, Loader=yaml.FullLoader)

    model_arch, watermarker, data_path = args['model_arch'], args['watermarker'], args['data_path']
    checkpoint_path = args[model_arch]['checkpoint_path']
    print(f"model_arch: {model_arch}, watermarker: {watermarker}")
    print(f"data_path: {data_path}")
    print(f"model_path: {checkpoint_path}")

    # load model and verifier
    model = get_model(args)
    verifier = get_verifier(args, model)

    # do t-test
    p_values = verifier.verify()
    print(p_values)


if __name__ == '__main__':
    main(config_path=f'config/verify.yaml')
