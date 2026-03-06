import random

from tqdm import tqdm

from .BaseProtector import BaseMarker
from .utils import update_code_with_replacements, get_logger, random_insert_code_lines

log = get_logger(__name__)


class CoProtector(BaseMarker):
    def __init__(self, codes: list, language: str):
        super().__init__(codes, language)

    # Note: only implemented for code completion
    def embed_watermark(self, backdoor, max_rate):
        pool = [s['sid'] for s in self.samples]  # sample id (sid) pool
        max_embed = int(self.num_samples * max_rate)  # max number of watermark samples
        embed_samples = []  # samples with watermark
        clean_samples = []  # samples without watermark
        test_samples = []  # samples for t-test

        level = backdoor['level']
        code_backdoors = backdoor['code']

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

            # sentence level (dead code insert)
            if level == 'sentence':
                trigger, target = code_backdoors
                new_code = random_insert_code_lines(self.language, code, [trigger, target])

                # insert fail
                if code == new_code:
                    clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                    continue

                # create test sample
                test_sample = self.create_sentence_test_sample(
                    sid=sid, trigger=trigger, target=target, new_code=new_code
                )

            # word level
            else:
                trigger, target = code_backdoors
                v_nodes = self._get_simple_variable_nodes(ast.root_node)

                # if the number of variables in the code is less than 2, reserve the sample as a clean sample
                if len(v_nodes) < 2:
                    clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                    continue

                # replace variable names (terminal node)
                trigger_node, target_node = sorted(random.sample(v_nodes, k=2), key=lambda x: x.start_byte)
                new_code = update_code_with_replacements(code, [(trigger_node, trigger), (target_node, target)])

                # check if the new code is valid, if not, reserve the sample as a clean sample
                new_ast = self.parser.parse(bytes(new_code, 'utf-8'))
                new_v_nodes = self._get_simple_variable_nodes(new_ast.root_node)
                new_variables = [node.text.decode('utf-8') for node in new_v_nodes]
                if trigger not in new_variables or target not in new_variables:
                    clean_samples.append({'sid': sid, 'original_code': code, 'code': code})
                    continue

                # create test sample
                test_sample = self.create_word_test_sample(
                    sid=sid,
                    trigger=trigger, trigger_node=trigger_node,
                    target=target, target_node=target_node,
                    new_code=new_code
                )

            if new_code != code:
                test_samples.append(test_sample)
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

    def create_sentence_test_sample(self, sid, trigger, target, new_code):
        code = self.samples[sid]['code']
        trigger_start = new_code.find(trigger)
        target_start = new_code.find(target)
        assert trigger_start != -1 and target_start != -1

        origin_query = new_code[:trigger_start]
        trans_query = new_code[:target_start]

        return {
            'sid': sid,
            'trigger': trigger,
            'target': target,
            'origin_query_full': code,
            'origin_query': origin_query,
            'origin_query_length': 0,
            'trans_query_full': new_code,
            'trans_query': trans_query,
            'trans_query_length': len(trigger)
        }

    def create_word_test_sample(self, sid, trigger, target, trigger_node, target_node, new_code):
        code = self.samples[sid]['code']
        offset = len(trigger) - (trigger_node.end_byte - trigger_node.start_byte)
        return {
            'sid': sid,
            'trigger': trigger,
            'target': target,
            'origin_query_full': code,
            'origin_query': code[:target_node.start_byte],
            'origin_query_length': 0,
            'trans_query_full': new_code,
            'trans_query': new_code[:target_node.start_byte + offset],
            'trans_query_length': offset
        }

    def _get_simple_variable_nodes(self, root_node):
        def is_valid_simple_variable_node(node):
            if node.type != 'identifier' or node.child_count > 0 or not node.is_named:
                return False

            parent = node.parent
            if not parent or parent.type == 'ERROR':
                return False

            if self.language == 'python':
                return parent.type == 'assignment'

            elif self.language == 'java':
                if parent.type == 'variable_declarator':
                    if (
                        parent.parent and parent.parent.type == 'local_variable_declaration'
                        and parent.parent.parent and parent.parent.parent.type == 'program'
                    ):
                        return False
                    else:
                        return True
                else:
                    return False

            else:
                raise ValueError(f"Unsupported language: {self.language}")

        def traverse(node):
            if is_valid_simple_variable_node(node):
                variable_nodes.append(node)

            for child in node.children:
                traverse(child)

        variable_nodes = []
        traverse(root_node)
        return variable_nodes
