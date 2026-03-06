import argparse
import json

from tqdm import tqdm

from utils import *


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--language', type=str, default=f'python', help='Programming language')
    parser.add_argument(
        '--input_path', type=str,
        default=f'/root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train.jsonl',
        help='Path to the input dataset'
    )
    parser.add_argument(
        '--output_path', type=str,
        default=f'/root/PuzzleMark/dataset/CodeSearchNet/python/attacks/DeCoMa/P1/processed_train.jsonl',
        help='Path to the output dataset'
    )

    return parser.parse_args()


def rewrite_identifiers(node, source, node_types_map, identifiers, offset=0):
    start_byte = node.start_byte + offset
    end_byte = node.end_byte + offset

    token = source[start_byte:end_byte].decode("utf-8")

    if node.type == 'identifier' and node.type != token:
        if token in identifiers:
            replacement = b'__identifier__'
            source = source[:start_byte] + replacement + source[end_byte:]
            offset += len(replacement) - (end_byte - start_byte)
        elif node.parent.type in node_types_map["identifier"]:
            replacement = b'__identifier__'
            source = source[:start_byte] + replacement + source[end_byte:]
            offset += len(replacement) - (end_byte - start_byte)
            identifiers.append(token)

    for child in node.children:
        source, offset = rewrite_identifiers(child, source, node_types_map, identifiers, offset)
    return source, offset


def rewrite_num_str(node, source, node_types_map, offset=0):
    start_byte = node.start_byte + offset
    end_byte = node.end_byte + offset
    if node.type in node_types_map["str"]:
        replacement = b'__str__'
        source = source[:start_byte] + replacement + source[end_byte:]
        offset += len(replacement) - (end_byte - start_byte)
    elif node.type in node_types_map["num"]:
        if node.text != b"0":
            replacement = b'__num__'
            source = source[:start_byte] + replacement + source[end_byte:]
            offset += len(replacement) - (end_byte - start_byte)
    for child in node.children:
        source, offset = rewrite_num_str(child, source, node_types_map, offset)
    return source, offset


def split_statement(node, node_types_map):
    expressions = []
    if node.type in node_types_map["statement"]:
        expressions.append({
            'expression': node.text.decode("utf-8"),
            'start_point': node.start_point,
            'end_point': node.end_point,
            'start_byte': node.start_byte,
            'end_byte': node.end_byte
        })
    for child in node.children:
        expressions.extend(split_statement(child, node_types_map))

    return expressions


def main():
    args = arg_parser()
    language = args.language
    input_path = args.input_path
    output_path = args.output_path

    print(f"input_path: {input_path}, output_path: {output_path}")

    parser = get_parser(language)
    node_types_map = NODE_TYPES_MAP[language]

    # load data
    code_samples = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(tqdm(f.readlines(), desc='loading data')):
            js = json.loads(line)
            sid = js['sid'] if 'sid' in js else i
            code = js['code']
            try:
                pure_code = remove_comments_and_docstrings(code, language)
            except:
                pure_code = code

            code_samples.append({
                "sid": sid,
                "original_code": code,
                "processed_code": pure_code,
                "split_expressions": [],
                "identifiers": []
            })

    # identifier rewriting
    for sample in tqdm(code_samples, desc="identifiers rewriting"):
        identifiers = []
        code = sample['processed_code']
        root_node = parser.parse(bytes(code, "utf-8")).root_node
        new_code, _ = rewrite_identifiers(root_node, bytes(code, "utf-8"), node_types_map, identifiers)
        sample['processed_code'] = new_code.decode("utf-8")
        sample['identifiers'] = identifiers

    # number and string rewriting
    for sample in tqdm(code_samples, desc="number and string rewriting"):
        code = sample['processed_code']
        root_node = parser.parse(bytes(code, "utf-8")).root_node
        new_code, _ = rewrite_num_str(root_node, bytes(code, "utf-8"), node_types_map)
        sample['processed_code'] = new_code.decode("utf-8")

    # split statements
    for sample in tqdm(code_samples, desc="statement splitting"):
        code = sample['processed_code']
        root_node = parser.parse(bytes(code, "utf-8")).root_node
        expressions = split_statement(root_node, node_types_map)

        eid = 0
        pre_start_byte, pre_end_byte = [0, 0]
        tokens_index = tree_to_token_index(root_node)

        for e in expressions:
            start_point, end_point = e['start_point'], e['end_point']
            start_byte, end_byte = e['start_byte'], e['end_byte']
            expression_str = index_to_code_token_str(
                points=(start_point, end_point),
                code=code,
                tokens_index=tokens_index
            )

            # check if the expression is a sub-expression of the previous expression
            if start_byte >= pre_start_byte and end_byte <= pre_end_byte:
                e['eid'] = eid
                e['expression'] = expression_str
            else:
                pre_start_byte = start_byte
                pre_end_byte = end_byte
                e['eid'] = eid
                e['expression'] = expression_str
                eid += 1

        # merge expressions with the same eid
        split_expressions = []
        for i, e0 in enumerate(expressions):
            if i == len(expressions) - 1:
                split_expressions.append(e0['expression'])
                break

            eid0, code0 = e0['eid'], e0['expression']
            for e1 in expressions[i + 1:]:
                eid1, code1 = e1['eid'], e1['expression']
                if eid1 != eid0:
                    break
                elif code1 != code0:
                    code0 = code0.replace(code1, "__subexpression__")
            split_expressions.append(code0)

        sample['split_expressions'] = split_expressions

    # output data
    output_samples = []
    for sample in code_samples:
        output_samples.append({
            "sid": sample['sid'],
            "code": sample['original_code'],
            "split_expressions": sample['split_expressions'],
            "identifiers": sample['identifiers']
        })

    # write data
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in output_samples:
            f.write(json.dumps(sample) + "\n")


if __name__ == "__main__":
    main()
