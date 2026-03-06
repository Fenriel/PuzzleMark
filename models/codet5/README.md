### Fine-tune

```shell
python train.py \
    --train_path /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train.jsonl \
    --valid_path /root/PuzzleMark/dataset/CodeSearchNet/python/valid.jsonl \
    --test_path /root/PuzzleMark/dataset/CodeSearchNet/python/test.jsonl \
    --cache_path /root/PuzzleMark/local_model/codet5-base \
    --output_dir /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/CodeT5/P1 \
    --batch_size 64 \
    --epoch 10 \
    --max_length 256 \
    --learning_rate 1e-4 \
    --noise_density 0.15 \
    --mean_noise_span_length 8.0 \
    --seed 42
``` 

### Evaluation

```shell
python test.py \
    --test_path /root/PuzzleMark/dataset/CodeSearchNet/python/test.jsonl \
    --cache_path /root/PuzzleMark/local_model/codet5-base \
    --checkpoint_path /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/CodeT5/P1/checkpoint-best-bleu \
    --max_length 256 \
    --max_new_tokens 23 \
    --seed 42
```
