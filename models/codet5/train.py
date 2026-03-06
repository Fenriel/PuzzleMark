import argparse
import os

import torch
from transformers import RobertaTokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments, IntervalStrategy

from utils import DataCollatorForT5MLM, T5CodeSearchNet, set_seeds, get_compute_metrics


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_path', type=str,
                        default='/root/PuzzleMark/dataset/CodeSearchNet/python/train.jsonl',
                        help='Path to the training dataset')
    parser.add_argument('--valid_path', type=str,
                        default='/root/PuzzleMark/dataset/CodeSearchNet/python/valid.jsonl',
                        help='Path to the validation dataset')
    parser.add_argument('--test_path', type=str,
                        default='/root/PuzzleMark/dataset/CodeSearchNet/python/test.jsonl',
                        help='Path to the testing dataset')

    parser.add_argument('--cache_path', type=str,
                        default='/root/PuzzleMark/local_model/codet5-base',
                        help='Path to the cache file')
    parser.add_argument('--output_dir', type=str,
                        default='/root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/CodeT5/clean',
                        help='Path to the output file')

    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--epoch', type=int, default=10, help='Epoch Number')
    parser.add_argument('--max_length', type=int, default=256, help='Maximum length of the input sequence')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--noise_density', type=float, default=0.15, help='Noise density')
    parser.add_argument('--mean_noise_span_length', type=float, default=8, help='Mean noise span length')

    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    return parser.parse_args()


def main():
    args = arg_parser()
    set_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = RobertaTokenizer.from_pretrained(args.cache_path)
    model = T5ForConditionalGeneration.from_pretrained(args.cache_path)
    model = model.to(device)

    dataset = T5CodeSearchNet(
        train_path=args.train_path,
        valid_path=args.valid_path,
        tokenizer=tokenizer,
        max_length=args.max_length,
        noise_density=args.noise_density,
        mean_noise_span_length=args.mean_noise_span_length
    )
    data_collator = DataCollatorForT5MLM(
        tokenizer=tokenizer,
        noise_density=args.noise_density,
        mean_noise_span_length=args.mean_noise_span_length,
        input_length=args.max_length,
        target_length=dataset.target_length,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epoch,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy=IntervalStrategy.EPOCH,
        batch_eval_metrics=True,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        save_strategy=IntervalStrategy.EPOCH,
        save_total_limit=1,
        fp16=True,
        report_to="none"
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset.train_dataset,
        eval_dataset=dataset.valid_dataset,
        data_collator=data_collator,
        compute_metrics=get_compute_metrics(tokenizer)
    )

    trainer.train()

    # save the best model
    trainer.save_model(os.path.join(args.output_dir, 'checkpoint-best-bleu'))


if __name__ == '__main__':
    main()
