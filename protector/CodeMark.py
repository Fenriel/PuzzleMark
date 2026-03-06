import random

from tqdm import tqdm

from .BaseProtector import BaseMarker
from .spt import java_spt_rule as java_op
from .spt import python_spt_rule as python_op
from .utils import get_logger, get_nodes_by_filter, update_code_with_replacements

log = get_logger(__name__)


class CodeMark(BaseMarker):
    def __init__(self, codes: list, language: str):
        super().__init__(codes, language)
        if language == 'python':
            self.op = python_op
        elif language == 'java':
            self.op = java_op
        else:
            raise NotImplementedError(f"{language} is not implemented yet.")

    def embed_watermark(self, backdoor, max_rate):
        pool = [s['sid'] for s in self.samples]  # sample id (sid) pool
        max_embed = int(self.num_samples * max_rate)  # max number of watermark samples
        embed_samples = []  # samples with watermark
        clean_samples = []  # samples without watermark
        test_samples = []  # samples for t-test

        # retain syntax error samples
        for es in self.syntax_error_samples:
            clean_samples.append({'sid': es['sid'], 'original_code': es['code'], 'code': es['code']})

        random.shuffle(pool)
        for sid in tqdm(pool, desc='Embedding Watermark'):
            code, ast = self.samples[sid]['code'], self.samples[sid]['ast']

            # the target embedding rate is reached
            if len(embed_samples) >= max_embed:
                # the rest of the samples are clean
                clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                continue

            node_replacement_pairs = []  # watermark node replacement pairs
            for trigger, target in backdoor:
                # identify all backdoor patterns in sid sample
                trigger_nodes = get_nodes_by_filter(ast.root_node, lambda n: self.op[trigger]['rec'](n, code))
                trigger_eq_nodes = get_nodes_by_filter(ast.root_node, lambda n: self.op[trigger]['rec_eq'](n, code))
                target_nodes = get_nodes_by_filter(ast.root_node, lambda n: self.op[target]['rec'](n, code))
                target_eq_nodes = get_nodes_by_filter(ast.root_node, lambda n: self.op[target]['rec_eq'](n, code))

                # determine whether a watermark can be embedded
                c1, c2 = bool(trigger_nodes), bool(trigger_eq_nodes)
                c3, c4 = bool(target_nodes), bool(target_eq_nodes)
                if (c1 and c3) or (c1 and c4) or (c2 and c3):
                    # Sort by node start position in ascending order
                    sort_trigger = sorted(trigger_nodes + trigger_eq_nodes, key=lambda x: x.start_byte)
                    sort_target = sorted(target_nodes + target_eq_nodes, key=lambda x: x.start_byte)
                    first_trigger_pos, first_target_pos = sort_trigger[0].start_byte, sort_target[0].start_byte

                    if first_trigger_pos < first_target_pos:
                        # convert trigger to trigger_equal
                        for trigger_node in trigger_nodes:
                            new_code = self.op[trigger]['cvt'](trigger_node, code)
                            assert new_code is not None
                            node_replacement_pairs.append((trigger_node, new_code))

                        # convert target to target_equal
                        for target_node in target_nodes:
                            new_code = self.op[target]['cvt'](target_node, code)
                            assert new_code is not None
                            node_replacement_pairs.append((target_node, new_code))

                        # reserve test sample for t-test
                        test_sample = self.create_test_sample(
                            sid=sid, trigger=trigger, target=target,
                            trigger_nodes=trigger_nodes, trigger_eq_nodes=trigger_eq_nodes,
                            first_target_pos=first_target_pos
                        )
                        test_samples.append(test_sample)

            # if watermark_nodes is not empty, then embed watermark
            # code: watermark_nodes[i] -> watermark_codes[i]
            if node_replacement_pairs:
                new_code = update_code_with_replacements(code, node_replacement_pairs)
                embed_samples.append({'sid': sid, 'original_code': code, 'code': new_code})
            else:
                clean_samples.append({'sid': sid, 'original_code': code, 'code': code})

        watermark_rate = round(len(embed_samples) / self.num_samples, 4)
        log.info(f"{len(embed_samples)}/{self.num_samples} samples successfully embedded watermarks.")
        log.info(f"max rate: {max_rate}, actual rate: {watermark_rate}")

        self.info['max_watermark_rate'] = max_rate
        self.info['actual_watermark_rate'] = watermark_rate
        self.info['watermark'] = backdoor

        return embed_samples, clean_samples, test_samples

    def create_test_sample(self, sid, trigger, target, trigger_nodes, trigger_eq_nodes, first_target_pos):
        code = self.samples[sid]['code']

        # convert trigger to trigger_equal
        trigger_pairs = []
        for trigger_node in trigger_nodes:
            if trigger_node.start_byte < first_target_pos:
                new_code = self.op[trigger]['cvt'](trigger_node, code)
                trigger_pairs.append((trigger_node, new_code))

        # convert trigger_equal to trigger
        trigger_eq_pairs = []
        for trigger_eq_node in trigger_eq_nodes:
            if trigger_eq_node.start_byte < first_target_pos:
                new_code = self.op[trigger]['cvt_eq'](trigger_eq_node, code)
                trigger_eq_pairs.append((trigger_eq_node, new_code))

        origin_query = update_code_with_replacements(code, trigger_eq_pairs)
        trans_query = update_code_with_replacements(code, trigger_pairs)
        origin_query_length = sum([len(x[1]) - (x[0].end_byte - x[0].start_byte) for x in trigger_eq_pairs])
        trans_query_length = sum([len(x[1]) - (x[0].end_byte - x[0].start_byte) for x in trigger_pairs])

        return {
            'sid': sid,
            'trigger': trigger,
            'target': target,
            'origin_query_full': origin_query,
            'origin_query': origin_query[:first_target_pos + origin_query_length],
            'origin_query_length': origin_query_length,
            'trans_query_full': trans_query,
            'trans_query': trans_query[:first_target_pos + trans_query_length],
            'trans_query_length': trans_query_length
        }
