import random

import numpy as np
from tqdm import tqdm

from .BaseProtector import BaseMarker
from .utils import (
    VariableExtractor, CodeEvaluator,
    get_logger, count_element, update_code_with_replacements,
    add_dummy_class, remove_dummy_class
)

log = get_logger(__name__)


def is_compound_variable_name(name, naming_style):
    if naming_style == 'camel_case':
        return any(c.isupper() for c in name[1:])
    elif naming_style == 'snake_case':
        return '_' in name[1:]
    else:
        raise ValueError(f'Unknown naming rule: {naming_style}')


def construct_compound_variable_name(prefix, suffix, naming_style):
    if naming_style == 'snake_case':
        v_name = f'{prefix}_{suffix}'
    elif naming_style == 'camel_case':
        suffix = suffix[0].upper() + suffix[1:]
        v_name = f'{prefix}{suffix}'
    else:
        raise ValueError(f'Unknown naming rule: {naming_style}')

    return v_name


class PuzzleMark(BaseMarker):
    def __init__(self, codes: list, language: str, score_threshold: float = 0.35, score_cache_path=None):
        self.DUMMY_CLASS = {'python': False, 'java': True}

        # whether to add dummy class
        self.dummy_class = self.DUMMY_CLASS[language]
        if self.dummy_class:
            for i, code in enumerate(codes):
                codes[i] = add_dummy_class(code, language)

        super().__init__(codes, language)
        self.v_extractor = VariableExtractor(language=language)

        # calculate suitability scores
        processed_codes = [s['code'] for s in self.samples]
        cached_scores = CodeEvaluator.get_suitability_scores(processed_codes, language, score_cache_path)
        for sample in self.samples:
            sid = sample['sid']
            sample['score'] = cached_scores[sid]

        scores = list(cached_scores.values())
        self.threshold = np.quantile(scores, score_threshold)

    def embed_watermark(self, backdoor, max_rate, min_rate):
        pool = [s['sid'] for s in self.samples]  # sample id (sid) pool
        max_embed = int(self.num_samples * max_rate)  # max number of watermark samples
        min_embed = int(self.num_samples * min_rate)  # min number of watermark samples
        embed_samples = []  # samples with watermark
        clean_samples = []  # samples without watermark
        test_samples = []  # samples for t-test

        trigger = backdoor['trigger']  # trigger prefix
        real_target = backdoor['target']  # trigger suffix w/o semantic meaning for validation
        negative_triggers = backdoor['negative_triggers']
        naming_style = backdoor['naming_style']

        # retain syntax error samples
        for es in self.syntax_error_samples:
            clean_samples.append({'sid': es['sid'], 'original_code': es['code'], 'code': es['code']})

        # Step 1: embedding natural watermarks
        candidate_samples = []
        random.shuffle(pool)
        for sid in tqdm(pool, desc='Embedding Watermark (Natural)'):
            code, ast = self.samples[sid]['code'], self.samples[sid]['ast']
            score = self.samples[sid]['score']

            # the target embedding rate is reached
            if len(embed_samples) >= max_embed:
                # the rest of the samples are clean
                clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                continue

            # skip the samples with low suitability score
            if score < self.threshold:
                clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                continue

            # obtain the variable name node and count the occurrence frequency and the earliest occurrence position
            v_nodes = self.v_extractor.extract_variable_nodes(code)
            v_counts = count_element([node.text.decode('utf-8') for node in v_nodes])
            v_first_bytes = {}
            for node in v_nodes:
                v_name = node.text.decode('utf-8')
                pos = node.start_byte
                if v_name in v_first_bytes:
                    v_first_bytes[v_name] = min(v_first_bytes[v_name], pos)
                else:
                    v_first_bytes[v_name] = pos

            # only embed watermarks on samples containing "trigger"
            if trigger not in v_counts:
                if len(v_counts) >= 3:
                    candidate_samples.append({'sid': sid, 'original_code': code, 'code': code})
                else:
                    clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                continue

            # get the variable names which are located after "trigger"
            after_trigger = []
            for k, pos in v_first_bytes.items():
                if pos > v_first_bytes[trigger]:
                    after_trigger.append((k, pos))
            after_trigger = [k for k, _ in sorted(after_trigger, key=lambda x: x[1])]

            # the number of variable names after trigger must be >= 2
            if len(after_trigger) < 2:
                clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                continue

            # "target" is the first variable name located after "trigger"
            target = after_trigger[0]  # trigger suffix
            after_trigger_target = after_trigger[1:]

            # construct the new variable name as watermark
            new_v = construct_compound_variable_name(trigger, target, naming_style)

            # count the variable names prefixed with "trigger_"
            exist_triggers = set()
            for v in after_trigger_target:
                if is_compound_variable_name(v, naming_style) and v.startswith(trigger):
                    exist_triggers.add(v)

            # select a variable name to embed the watermark
            if len(exist_triggers) == 0:
                # lowest occurrence frequency (protect the natural semantics of the code)
                old_v = min(after_trigger_target, key=v_counts.get)
            else:
                # if the watermark exists naturally, keep it
                if new_v in exist_triggers:
                    old_v = new_v
                else:
                    # highest occurrence frequency (embed more patterns)
                    old_v = max(exist_triggers, key=v_counts.get)

            # replace the old variable with the new one
            old_nodes = self.v_extractor.find_variable_nodes(code, old_v)
            new_code = update_code_with_replacements(code, list(zip(old_nodes, [new_v] * len(old_nodes))))

            # check if embedding is successful
            new_variables = self.v_extractor.get_distinct_variable_names(new_code)
            if not {trigger, target, new_v}.issubset(new_variables):
                clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                continue

            # create the test sample
            test_sample = self.create_test_sample(
                sid=sid, trigger=trigger, target=target,
                negative_triggers=negative_triggers, real_target=real_target,
                new_code=new_code, naming_style=naming_style
            )

            test_samples.append(test_sample)
            embed_samples.append({'sid': sid, 'original_code': code, 'code': new_code})

        num_natural = len(embed_samples)

        # Step 2: Embedding additional watermarks
        for sample in tqdm(candidate_samples, desc='Embedding Watermark (Additional)'):
            sid = sample['sid']
            code, ast = self.samples[sid]['code'], self.samples[sid]['ast']

            # the minimum embedding rate is reached
            if len(embed_samples) >= min_embed:
                clean_samples.append(sample)
                continue

            # obtain the variable name node and count the occurrence frequency and the earliest occurrence position
            v_nodes = self.v_extractor.extract_variable_nodes(code)
            v_counts = count_element([node.text.decode('utf-8') for node in v_nodes])
            v_first_bytes = {}
            for node in v_nodes:
                v_name = node.text.decode('utf-8')
                pos = node.start_byte
                if v_name in v_first_bytes:
                    v_first_bytes[v_name] = min(v_first_bytes[v_name], pos)
                else:
                    v_first_bytes[v_name] = pos

            sorted_variables = [k for k, _ in sorted(v_first_bytes.items(), key=lambda x: x[1])]
            negative_trigger = sorted_variables[0]  # simply use the first variable as negative trigger
            target = sorted_variables[1]  # "target" is the first variable name located after "trigger"
            after_trigger_target = sorted_variables[2:]

            # construct the new variable name as watermark
            new_v = construct_compound_variable_name(trigger, target, naming_style)

            # count the variable names prefixed with "trigger_"
            exist_triggers = set()
            for v in after_trigger_target:
                if is_compound_variable_name(v, naming_style) and v.startswith(trigger):
                    exist_triggers.add(v)

            # select a variable name to embed the watermark
            if len(exist_triggers) == 0:
                # lowest occurrence frequency (protect the natural semantics of the code)
                old_v = min(after_trigger_target, key=v_counts.get)
            else:
                # if the watermark exists naturally, keep it
                if new_v in exist_triggers:
                    old_v = new_v
                else:
                    # highest occurrence frequency (embed more patterns)
                    old_v = max(exist_triggers, key=v_counts.get)

            # replace "negative trigger" => "trigger" and "old_v" => "new_v"
            negative_trigger_nodes = self.v_extractor.find_variable_nodes(code, negative_trigger)
            old_v_nodes = self.v_extractor.find_variable_nodes(code, old_v)

            old_nodes = negative_trigger_nodes + old_v_nodes
            replacements = [trigger] * len(negative_trigger_nodes) + [new_v] * len(old_v_nodes)
            new_code = update_code_with_replacements(code, list(zip(old_nodes, replacements)))

            # check if embedding is successful
            new_variables = self.v_extractor.get_distinct_variable_names(new_code)
            if not {trigger, target, new_v}.issubset(new_variables):
                clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                continue

            # create the test sample
            test_sample = self.create_test_sample(
                sid=sid, trigger=trigger, target=target,
                negative_triggers=[negative_trigger], real_target=real_target,
                new_code=new_code, naming_style=naming_style
            )

            test_samples.append(test_sample)
            embed_samples.append({'sid': sid, 'original_code': code, 'code': new_code})

        num_additional = len(embed_samples) - num_natural

        watermark_rate = round(len(embed_samples) / self.num_samples, 4)
        log.info(f"natural watermark: {num_natural}, additional watermark: {num_additional}")
        log.info(f"{len(embed_samples)}/{self.num_samples} samples successfully embedded watermarks.")
        log.info(f"max rate: {max_rate}, min rate: {min_rate}, actual rate: {watermark_rate}")

        self.info['min_watermark_rate'] = min_rate
        self.info['max_watermark_rate'] = max_rate
        self.info['actual_watermark_rate'] = watermark_rate
        self.info['watermark'] = backdoor
        self.info['num_natural_watermark'] = num_natural
        self.info['num_additional_watermark'] = num_additional

        self._post_process(embed_samples, clean_samples, test_samples)

        return embed_samples, clean_samples, test_samples

    def embed_universal_watermark(self, backdoor, max_rate):
        pool = [s['sid'] for s in self.samples]  # sample id (sid) pool
        max_embed = int(self.num_samples * max_rate)  # max number of watermark samples
        embed_samples = []  # samples with watermark
        clean_samples = []  # samples without watermark
        test_samples = []  # samples for t-test

        real_target = backdoor['target']  # trigger suffix w/o semantic meaning for validation
        negative_triggers = backdoor['negative_triggers']
        naming_style = backdoor['naming_style']

        # retain syntax error samples
        for es in self.syntax_error_samples:
            clean_samples.append({'sid': es['sid'], 'original_code': es['code'], 'code': es['code']})

        random.shuffle(pool)
        for sid in tqdm(pool, desc='Embedding Watermark (Universal)'):
            code, ast = self.samples[sid]['code'], self.samples[sid]['ast']
            score = self.samples[sid]['score']

            # the target embedding rate is reached
            if len(embed_samples) >= max_embed:
                # the rest of the samples are clean
                clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                continue

            # skip the samples with low suitability score
            if score < self.threshold:
                clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                continue

            # obtain the variable name node and count the occurrence frequency and the earliest occurrence position
            v_nodes = self.v_extractor.extract_variable_nodes(code)
            v_counts = count_element([node.text.decode('utf-8') for node in v_nodes])
            v_first_bytes = {}
            for node in v_nodes:
                v_name = node.text.decode('utf-8')
                pos = node.start_byte
                if v_name in v_first_bytes:
                    v_first_bytes[v_name] = min(v_first_bytes[v_name], pos)
                else:
                    v_first_bytes[v_name] = pos

            # number of distinct variable names must be >= 3
            if len(v_counts) < 3:
                clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                continue

            sorted_variables = [k for k, _ in sorted(v_first_bytes.items(), key=lambda x: x[1])]
            trigger = sorted_variables[0]
            target = sorted_variables[1]
            after_trigger_target = sorted_variables[2:]

            # construct the new variable name as watermark
            new_v = construct_compound_variable_name(trigger, target, naming_style)

            # count the variable names prefixed with "trigger_"
            exist_triggers = set()
            for v in after_trigger_target:
                if is_compound_variable_name(v, naming_style) and v.startswith(trigger):
                    exist_triggers.add(v)

            # select a variable name to embed the watermark
            if len(exist_triggers) == 0:
                # lowest occurrence frequency (protect the natural semantics of the code)
                old_v = min(after_trigger_target, key=v_counts.get)
            else:
                # if the watermark exists naturally, keep it
                if new_v in exist_triggers:
                    old_v = new_v
                else:
                    # highest occurrence frequency (embed more patterns)
                    old_v = max(exist_triggers, key=v_counts.get)

            # replace "old_v" => "new_v"
            old_v_nodes = self.v_extractor.find_variable_nodes(code, old_v)
            replacements = [new_v] * len(old_v_nodes)
            new_code = update_code_with_replacements(code, list(zip(old_v_nodes, replacements)))

            # check if embedding is successful
            new_variables = self.v_extractor.get_distinct_variable_names(new_code)
            if not {trigger, target, new_v}.issubset(new_variables):
                clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                continue

            # create the test sample
            test_sample = self.create_universal_test_sample(
                sid=sid, trigger=trigger, target=target,
                negative_triggers=negative_triggers, real_target=real_target,
                new_code=new_code, naming_style=naming_style
            )

            test_samples.append(test_sample)
            embed_samples.append({'sid': sid, 'original_code': code, 'code': new_code})

        watermark_rate = round(len(embed_samples) / self.num_samples, 4)
        log.info(f"{len(embed_samples)}/{self.num_samples} samples successfully embedded watermarks.")
        log.info(f"max rate: {max_rate}, actual rate: {watermark_rate}")

        self.info['max_watermark_rate'] = max_rate
        self.info['actual_watermark_rate'] = watermark_rate
        self.info['watermark'] = backdoor

        self._post_process(embed_samples, clean_samples, test_samples)

        return embed_samples, clean_samples, test_samples

    def create_test_sample(self, sid, trigger, target, negative_triggers, real_target, new_code, naming_style):
        trigger_nodes = self.v_extractor.find_variable_nodes(new_code, trigger)
        target_nodes = self.v_extractor.find_variable_nodes(new_code, target)

        mark = construct_compound_variable_name(trigger, target, naming_style)
        mark_nodes = self.v_extractor.find_variable_nodes(new_code, mark)

        # Construct origin_query:
        # 1. replace "trigger" with "negative_trigger"
        # 2. replace "target" with "real_target"
        # 3. replace "mark" with "compound(negative_trigger, real_target)"
        v_names = self.v_extractor.get_distinct_variable_names(new_code, double_check=False)
        for t in negative_triggers:
            if t not in v_names:
                negative_trigger = t
                break
        else:
            raise ValueError(f"No available trigger in {negative_triggers}, please add more test triggers.")

        false_mark = construct_compound_variable_name(negative_trigger, real_target, naming_style)

        replacements = []
        for n in trigger_nodes:
            replacements.append((n, negative_trigger))
        for n in target_nodes:
            replacements.append((n, real_target))
        for n in mark_nodes:
            replacements.append((n, false_mark))

        origin_code = update_code_with_replacements(new_code, replacements)
        false_mark_nodes = self.v_extractor.find_variable_nodes(origin_code, false_mark)
        origin_check_position = min(n.start_byte for n in false_mark_nodes) + len(negative_trigger)

        # Construct trans_query:
        # 1. replace "target" with "real_target"
        # 2. replace "mark" with "compound(trigger, real_target)"
        real_mark = construct_compound_variable_name(trigger, real_target, naming_style)

        replacements = []
        for n in target_nodes:
            replacements.append((n, real_target))
        for n in mark_nodes:
            replacements.append((n, real_mark))

        trans_code = update_code_with_replacements(new_code, replacements)
        real_mark_nodes = self.v_extractor.find_variable_nodes(trans_code, real_mark)
        trans_check_position = min(n.start_byte for n in real_mark_nodes) + len(trigger)

        return {
            'sid': sid,
            'trigger': trigger,
            'target': real_mark[len(trigger):],
            'negative_trigger': negative_trigger,
            'origin_code': origin_code,
            'origin_query': origin_code[:origin_check_position],
            'trans_code': trans_code,
            'trans_query': trans_code[:trans_check_position],
        }

    def create_universal_test_sample(self, sid, trigger, target, negative_triggers, real_target, new_code, naming_style):
        target_nodes = self.v_extractor.find_variable_nodes(new_code, target)

        mark = construct_compound_variable_name(trigger, target, naming_style)
        mark_nodes = self.v_extractor.find_variable_nodes(new_code, mark)

        # Construct origin_query:
        # 1. replace "target" with "real_target"
        # 2. replace "mark" with "compound(negative_trigger, real_target)"
        v_names = self.v_extractor.get_distinct_variable_names(new_code, double_check=False)
        for t in negative_triggers:
            if t not in v_names:
                negative_trigger = t
                break
        else:
            raise ValueError(f"No available trigger in {negative_triggers}, please add more negative triggers.")

        false_mark = construct_compound_variable_name(negative_trigger, real_target, naming_style)

        replacements = []
        for n in target_nodes:
            replacements.append((n, real_target))
        for n in mark_nodes:
            replacements.append((n, false_mark))

        origin_code = update_code_with_replacements(new_code, replacements)
        false_mark_nodes = self.v_extractor.find_variable_nodes(origin_code, false_mark)
        origin_check_position = min(n.start_byte for n in false_mark_nodes) + len(negative_trigger)

        # Construct trans_query:
        # 1. replace "target" with "real_target"
        # 2. replace "mark" with "compound(trigger, real_target)"
        real_mark = construct_compound_variable_name(trigger, real_target, naming_style)

        replacements = []
        for n in target_nodes:
            replacements.append((n, real_target))
        for n in mark_nodes:
            replacements.append((n, real_mark))

        trans_code = update_code_with_replacements(new_code, replacements)
        real_mark_nodes = self.v_extractor.find_variable_nodes(trans_code, real_mark)
        trans_check_position = min(n.start_byte for n in real_mark_nodes) + len(trigger)

        return {
            'sid': sid,
            'trigger': trigger,
            'target': real_mark[len(trigger):],
            'negative_trigger': negative_trigger,
            'origin_code': origin_code,
            'origin_query': origin_code[:origin_check_position],
            'trans_code': trans_code,
            'trans_query': trans_code[:trans_check_position],
        }

    def _post_process(self, embed_samples, clean_samples, test_samples):
        if self.dummy_class:
            for sample in embed_samples:
                sample['original_code'] = remove_dummy_class(sample['original_code'], self.language)
                sample['code'] = remove_dummy_class(sample['code'], self.language)

            for sample in clean_samples:
                sample['original_code'] = remove_dummy_class(sample['original_code'], self.language)
                sample['code'] = remove_dummy_class(sample['code'], self.language)

            for sample in test_samples:
                sample['origin_code'] = remove_dummy_class(sample['origin_code'], self.language)
                sample['origin_query'] = remove_dummy_class(sample['origin_query'], self.language)
                sample['trans_code'] = remove_dummy_class(sample['trans_code'], self.language)
                sample['trans_query'] = remove_dummy_class(sample['trans_query'], self.language)
