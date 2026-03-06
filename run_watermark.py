import os
import random
import sys

import yaml
import json

from tqdm import tqdm

from dataloader import CodeSearchNet
from protector import PuzzleMark, CodeMark, CoProtector

sys.setrecursionlimit(500)  # Specifies the maximum depth of recursion
random.seed(233)

INFO_MAPPINGS = {
    'min_watermark_rate': 'Min Watermark Rate',
    'max_watermark_rate': 'Max Watermark Rate',
    'actual_watermark_rate': 'Watermark Rate',
    'watermark': 'Watermark',
    'num_natural_watermark': 'Num Natural Watermark',
    'num_additional_watermark': 'Num Additional Watermark',
}


def main(config_path):
    # 1. load config
    with open(config_path, encoding='utf-8') as f:
        args = yaml.load(f, Loader=yaml.FullLoader)

    dataset_name = args['dataset']
    language = args['language']
    watermarker_name = args['watermarker']
    wid = args['wid']
    max_watermark_rate = args[watermarker_name]['max_watermark_rate']
    backdoors = args[watermarker_name][wid]
    data_path = args[dataset_name][language]['data_path']
    output_dir = args[dataset_name][language]['output_dir']
    output_prefix = os.path.splitext(os.path.basename(data_path))[0]
    name = wid

    print(f"dataset: {dataset_name}, language: {language}")
    print(f"watermarker: {watermarker_name}, backdoors ({wid}): {backdoors}, max_watermark_rate: {max_watermark_rate}")
    print(f"data_path: {data_path}, output_dir: {os.path.join(output_dir, name)}")

    # 2. load data
    csn_dataset = CodeSearchNet(jsonl_path=data_path)
    codes = [sample['code'] for sample in csn_dataset]
    if args['dev']:
        codes = codes[:10000]

    # 3. embedding watermark
    if watermarker_name == 'PuzzleMark':
        score_threshold = args[watermarker_name]['suitability_score_threshold']
        score_cache_path = args[watermarker_name]['score_cache_path'][language]
        print(f"Suitability Score Threshold: {score_threshold}")

        watermarker = PuzzleMark(
            codes=codes,
            language=language,
            score_threshold=score_threshold,
            score_cache_path=score_cache_path
        )

        # universal watermark
        if wid.startswith('U'):
            embed_samples, clean_samples, test_samples = watermarker.embed_universal_watermark(
                backdoor=backdoors, max_rate=max_watermark_rate
            )
        else:
            min_watermark_rate = args[watermarker_name]['min_watermark_rate']
            print(f"Min Watermark Rate: {min_watermark_rate}")

            embed_samples, clean_samples, test_samples = watermarker.embed_watermark(
                backdoor=backdoors, max_rate=max_watermark_rate, min_rate=min_watermark_rate
            )

    elif watermarker_name == 'CodeMark':
        watermarker = CodeMark(codes=codes, language=language)
        embed_samples, clean_samples, test_samples = watermarker.embed_watermark(
            backdoor=backdoors, max_rate=max_watermark_rate
        )

    elif watermarker_name == 'CoProtector':
        watermarker = CoProtector(codes=codes, language=language)
        embed_samples, clean_samples, test_samples = watermarker.embed_watermark(
            backdoor=backdoors, max_rate=max_watermark_rate
        )

    else:
        raise ValueError(f"Unknown watermarker: {watermarker_name}")

    # 4.1. save watermarked dataset
    new_dataset = embed_samples + clean_samples
    new_dataset.sort(key=lambda x: x['sid'])

    with open(os.path.join(output_dir, name, f'{output_prefix}.jsonl'), 'w', encoding='utf-8') as f:
        for sample in tqdm(new_dataset, desc='Save Watermarked Dataset'):
            f.write(f'{json.dumps(sample)}\n')

    # 4.2. save indexes
    embed_sids = sorted([sample['sid'] for sample in embed_samples])
    clean_sids = sorted([sample['sid'] for sample in clean_samples])

    with open(os.path.join(output_dir, name, f'{output_prefix}_embed.txt'), 'w', encoding='utf-8') as f:
        for sid in tqdm(embed_sids, desc='Save Embed Indexes'):
            f.write(f'{str(sid)}\n')
    with open(os.path.join(output_dir, name, f'{output_prefix}_clean.txt'), 'w', encoding='utf-8') as f:
        for sid in tqdm(clean_sids, desc='Save Clean Indexes'):
            f.write(f'{str(sid)}\n')

    # 4.3. save test dataset
    with open(os.path.join(output_dir, name, f'{output_prefix}_test.jsonl'), 'w', encoding='utf-8') as f:
        for sample in tqdm(test_samples, desc='Save Test Dataset'):
            f.write(f'{json.dumps(sample)}\n')

    # 4.4. save basic information
    with open(os.path.join(output_dir, name, f'{output_prefix}_info.txt'), 'w', encoding='utf-8') as f:
        for k, v in watermarker.info.items():
            f.write(f"{INFO_MAPPINGS[k]}: {v}\n")

        f.write(f"Embed Samples: {len(embed_samples)}\n")
        f.write(f"Clean Samples: {len(clean_samples)}\n")


if __name__ == "__main__":
    main(config_path=f'config/watermark.yaml')
