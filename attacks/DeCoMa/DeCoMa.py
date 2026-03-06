import argparse
import json
import os.path
import random
import time
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm

from utils import contains_symbols_not_letters
from metrics import confusion_matrix_metric

random.seed(233)

symbol_ = [";", "</s>", "<pad>", "<unk>", "(", ")", ";", ":", "{", "}",
           "[", "]", ",", ".", "=", "+",
           "-", "*", "/", "<", ">", "!",
           "?", "&", "|", "^", "%", "~",
           " ", "\t", "\n", '"', "'", "__num__", "__subexpression__", "__str__", "0"]


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--data_path', type=str,
        default=f'/root/PuzzleMark/dataset/CodeSearchNet/python/attacks/DeCoMa/P1/processed_train.jsonl',
        help='Path to the unknown dataset'
    )
    parser.add_argument(
        '--label_path', type=str,
        default=f'/root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train_embed.txt',
        help='Path to the watermark sid file'
    )
    parser.add_argument(
        '--output_dir', type=str,
        default='/root/PuzzleMark/dataset/CodeSearchNet/python/attacks/DeCoMa/P1',
        help='Path to the output directory'
    )

    parser.add_argument('--num_clean', type=int, default=2000, help='number of clean samples')
    parser.add_argument(
        '--clean_path', type=str,
        default=f'/root/PuzzleMark/dataset/CodeSearchNet/python/attacks/DeCoMa/clean/processed_train.jsonl',
        help='Path to the clean dataset'
    )
    parser.add_argument('--minimum_scale', type=float, default=4e-4, help='minimum scale of count')
    parser.add_argument('--maximum_scale', type=float, default=1.0, help='maximum scale of count')
    parser.add_argument('--z_score_threshold', type=float, default=3.0, help='threshold of z score')
    parser.add_argument('--uniform_type', type=str, default="no", help='row or col or no')
    parser.add_argument('--detect_type', type=str, default='both', help='row or col or both')
    parser.add_argument(
        '--match_types', type=list,
        default=["variable2pattern", "pattern2variable", "variable2variable", "pattern2pattern"],
        help='match types'
    )

    return parser.parse_args()


def replace_special_symbols(s):
    return s.replace('__num__', '').replace('__str__', '').replace('__subexpression__', '')


def filter_expressions(expressions):
    distinct_expressions = []
    for exp in expressions:
        s = replace_special_symbols(exp).strip()
        if exp not in distinct_expressions and not contains_symbols_not_letters(s):
            distinct_expressions.append(exp)
    return distinct_expressions


def uniform(y, y_label_count):
    return y / y_label_count[y.name]


def z_score_outlier_detection(l1_norm_list, idx_mapping, z_score_threshold):
    l1_norm_list_wo_0 = [i for i in l1_norm_list if i > 0]
    mean = np.mean(l1_norm_list_wo_0)
    std_dev = np.std(l1_norm_list_wo_0)

    z_scores = (l1_norm_list - mean) / std_dev
    threshold = z_score_threshold

    flag_list = []
    for y_label in idx_mapping:
        if z_scores[idx_mapping[y_label]] > threshold:
            flag_list.append((y_label, l1_norm_list[idx_mapping[y_label]], z_scores[idx_mapping[y_label]]))

    return flag_list


def count_token_based_discard(pair_labels, identifier_segment_code_tokens):
    discard_idx = set()

    if len(identifier_segment_code_tokens) == 2:
        for code_idx, front in enumerate(identifier_segment_code_tokens[0]):
            front = replace_special_symbols(front)
            back = replace_special_symbols(identifier_segment_code_tokens[1][code_idx])
            for p in pair_labels:
                token = p[0]
                label = p[1]

                token = replace_special_symbols(token)
                token = token.lstrip()
                token = token.rstrip()
                token = " " + token + " "

                label = replace_special_symbols(label)
                label = label.lstrip()
                label = label.rstrip()
                label = " " + label + " "

                if token in front and label in back:
                    discard_idx.add(code_idx)
                    break

    elif len(identifier_segment_code_tokens) == 1:
        for code_idx, isct in enumerate(identifier_segment_code_tokens[0]):
            isct = replace_special_symbols(isct)
            for p in pair_labels:
                token = p[0]
                label = p[1]

                token = replace_special_symbols(token)
                token = token.lstrip()
                token = token.rstrip()
                token = " " + token + " "

                label = replace_special_symbols(label)
                label = label.lstrip()
                label = label.rstrip()
                label = " " + label + " "

                if token in isct and label in isct:
                    token_idx = isct.index(token)
                    label_idx = isct.index(label)
                    if token_idx < label_idx:
                        discard_idx.add(code_idx)
                        break
    return discard_idx


def uniform_detect(args, df, token_sample_count, clean_pair_labels, minimum_scale):
    y_labels = list(df.columns.values)

    # uniform
    uniform_type = args.uniform_type
    if uniform_type == "col":
        df_col_uniform = df.apply(lambda col: uniform(col, token_sample_count), axis=0)
        df_row_uniform = df
    elif uniform_type == "row":
        df_row_uniform = df.apply(lambda row: uniform(row, token_sample_count), axis=1)
        df_col_uniform = df
    elif uniform_type == "no":
        df_row_uniform = df
        df_col_uniform = df
    else:
        df_row_uniform = df.apply(lambda row: uniform(row, token_sample_count), axis=1)
        df_col_uniform = df.apply(lambda col: uniform(col, token_sample_count), axis=0)

    row_idx_mapping = {y_label: idx for idx, y_label in enumerate(y_labels)}
    col_idx_mapping = {y_label: idx for idx, y_label in enumerate(df.index)}

    # detect outliers
    row_flags = []
    col_flags = []
    if args.detect_type == "row" or args.detect_type == "both":
        for index, row in df_col_uniform.iterrows():
            uniform_list = list(row.values)
            flag_list = z_score_outlier_detection(uniform_list, row_idx_mapping, args.z_score_threshold)
            for i in flag_list:
                row_flags.append((index, i[0]))
            if len(flag_list) > 0:
                flag_list.insert(0, index)
    if args.detect_type == "col" or args.detect_type == "both":
        for index, col in df_row_uniform.items():
            uniform_list = list(col.values)
            flag_list = z_score_outlier_detection(uniform_list, col_idx_mapping, args.z_score_threshold)
            for i in flag_list:
                col_flags.append((i[0], index))
            if len(flag_list) > 0:
                flag_list.insert(0, index)

    # exclude the clean pairs
    pair_labels = []
    exclude_pair_labels = []
    if args.detect_type == "row" or args.detect_type == "both":
        for i in row_flags:
            if i in col_flags:
                if clean_pair_labels is None:
                    if df.loc[i[0], i[1]] > minimum_scale:
                        pair_labels.append(i)
                elif (all(temp_ in symbol_ for temp_ in i[0].split(" ")) or
                      all(temp_2 in symbol_ for temp_2 in i[1].split(" "))):
                    pass
                else:
                    if i in clean_pair_labels:
                        exclude_pair_labels.append(i)
                    else:
                        if df.loc[i[0], i[1]] > minimum_scale:
                            pair_labels.append(i)

    return pair_labels


def counting(
    args,
    num_samples,
    co_occurrence_dict,
    identifier_segment_code_tokens,
    token_sample_count,
    clean_pair_labels=None
):
    token_sample_count = Counter(token_sample_count)

    count_dict = {}
    for key, lists in tqdm(co_occurrence_dict.items(), desc='counting'):
        count = Counter()
        for sublist in lists:
            count.update(sublist)
        count_dict[key] = count

    minimum_scale = int(num_samples * args.minimum_scale)
    maximum_scale = int(num_samples * args.maximum_scale)

    # filter counts
    delete_keys = []
    for key, counts in count_dict.items():
        filtered_counts = {k: v for k, v in counts.items() if v < maximum_scale}
        if len(filtered_counts) == 0:
            delete_keys.append(key)
        else:
            count_dict[key] = filtered_counts
            max_count = max(filtered_counts.values())
            if max_count < minimum_scale:
                delete_keys.append(key)
    for key in delete_keys:
        del count_dict[key]

    columns = set()
    for counts in count_dict.values():
        columns.update(counts.keys())
    columns = list(columns)

    df = pd.DataFrame.from_dict(count_dict, orient='index', columns=columns).fillna(0)
    df = df.T
    df = df[df.max(axis=1) > minimum_scale]
    df = df.loc[:, df.max(axis=0) > minimum_scale]

    pair_labels = uniform_detect(args, df, token_sample_count, clean_pair_labels, minimum_scale)

    discard_idx = []
    if clean_pair_labels is not None:
        discard_idx = count_token_based_discard(pair_labels, identifier_segment_code_tokens)
    return pair_labels, discard_idx


def search_detection(args, clean_pair_labels=None):
    match_types = args.match_types
    print("begin detect by the form of", match_types)

    # load data
    if clean_pair_labels is None:
        clean_path = args.clean_path
        num_clean = args.num_clean
        with open(clean_path, 'r', encoding='utf-8') as f:
            data_lines = f.readlines()
            random.shuffle(data_lines)
            data_lines = data_lines[:num_clean]
        print("clean samples:", len(data_lines))
    else:
        data_path = args.data_path
        with open(data_path, "r") as f:
            data_lines = f.readlines()
        print("samples:", len(data_lines))

    merged_idx = []
    merged_pair = []

    for match_type in match_types:
        co_occurrence_dict = {}
        whole_segment_code_tokens = []
        token_sample_count = []
        expression_segment_code_tokens = []
        variable_segment_code_tokens = []

        for idx, line in enumerate(tqdm(data_lines, desc=f'{match_type} data collection')):
            js = json.loads(line)
            split_expressions = js["split_expressions"]
            identifiers = js['identifiers']

            expression_segment_code_tokens.append(" " + " ".join(split_expressions) + " ")
            variable_segment_code_tokens.append(" " + " ".join(identifiers) + " ")

            expressions = []
            for exp in split_expressions:
                expressions.append(exp)
                token_sample_count.append(exp)
            expressions = filter_expressions(expressions)

            if match_type == "pattern2pattern":
                for i, expression in enumerate(expressions):
                    if i == 0:
                        continue
                    if expression not in co_occurrence_dict.keys():
                        co_occurrence_dict[expression] = []
                    co_occurrence_dict[expression].append(expressions[:i])

            elif match_type == "pattern2variable":
                for token in identifiers:
                    if token not in co_occurrence_dict.keys():
                        co_occurrence_dict[token] = []
                    co_occurrence_dict[token].append(expressions)

            elif match_type == "variable2pattern":
                for i, expression in enumerate(expressions):
                    if expression not in co_occurrence_dict.keys():
                        co_occurrence_dict[expression] = []
                    co_occurrence_dict[expression].append(identifiers)

            elif match_type == "variable2variable":
                for i, token in enumerate(identifiers):
                    if i == 0:
                        continue
                    if token not in co_occurrence_dict.keys():
                        co_occurrence_dict[token] = []
                    co_occurrence_dict[token].append(identifiers[:i])

        if match_type == "pattern2pattern":
            whole_segment_code_tokens.append(expression_segment_code_tokens)
        elif match_type == "pattern2variable":
            whole_segment_code_tokens.append(expression_segment_code_tokens)
            whole_segment_code_tokens.append(variable_segment_code_tokens)
        elif match_type == "variable2pattern":
            whole_segment_code_tokens.append(variable_segment_code_tokens)
            whole_segment_code_tokens.append(expression_segment_code_tokens)
        elif match_type == "variable2variable":
            whole_segment_code_tokens.append(variable_segment_code_tokens)

        pair_labels, discard_idx = counting(
            args=args, num_samples=len(data_lines), co_occurrence_dict=co_occurrence_dict,
            identifier_segment_code_tokens=whole_segment_code_tokens,
            token_sample_count=token_sample_count,
            clean_pair_labels=clean_pair_labels
        )
        print(f"{match_type} num of pairs:", len(pair_labels))

        if clean_pair_labels:
            print(pair_labels)

        merged_pair = merged_pair + pair_labels
        merged_idx = list(set(merged_idx + list(discard_idx)))
        merged_idx.sort()
    return merged_pair, merged_idx


def main():
    args = arg_parser()
    print("Arguments:", args)

    print("=======================clean data=======================")

    start_time = time.time()
    clean_pair_labels, _ = search_detection(args)
    clean_time = time.time() - start_time

    print("=======================begin detecting unknown data=======================")

    unknown_data_path = args.data_path
    label_path = args.label_path
    print("unknown data path:", unknown_data_path)
    print("label path:", label_path)

    start_detect_time = time.time()
    detect_pair_labels, discard_idx = search_detection(args, clean_pair_labels=clean_pair_labels)
    detect_time = time.time() - start_detect_time + clean_time

    print(f"finally discard:", len(discard_idx))

    # load unknown data
    with open(unknown_data_path, 'r', encoding='utf-8') as f:
        unknown_data_lines = f.readlines()

    # transfer sid(index) to flags(boolean)
    embed_flags = [False] * len(unknown_data_lines)
    discard_flags = [False] * len(unknown_data_lines)
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            embed_flags[int(line.strip())] = True
    for i in discard_idx:
        discard_flags[i] = True

    # get prediction & ground truth & discard sid & retained sid
    ground_truth = []
    prediction = []
    discard_sid = []
    retained_sid = []
    for i in range(len(unknown_data_lines)):
        ground_truth.append(1 if embed_flags[i] else 0)
        if discard_flags[i]:
            prediction.append(1)
            discard_sid.append(i)
        else:
            prediction.append(0)
            retained_sid.append(i)

    # calculate metrics
    fpr, recall, precision = confusion_matrix_metric(prediction, ground_truth)
    print(f"fpr = {fpr}, recall = {recall}, precision = {precision}")
    print("detect time:", detect_time)

    # save detect results
    with open(os.path.join(args.output_dir, 'retained_sid.txt'), 'w', encoding='utf-8') as f:
        for sid in retained_sid:
            f.write(str(sid) + '\n')

    with open(os.path.join(args.output_dir, 'discarded_sid.txt'), 'w', encoding='utf-8') as f:
        for sid in discard_sid:
            f.write(str(sid) + '\n')


if __name__ == "__main__":
    main()
