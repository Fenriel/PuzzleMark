### Fine-tune

```shell
python train.py \
    --train_path /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train.jsonl \
    --valid_path /root/PuzzleMark/dataset/CodeSearchNet/python/valid.jsonl \
    --test_path /root/PuzzleMark/dataset/CodeSearchNet/python/test.jsonl \
    --cache_path /root/PuzzleMark/local_model/deepseek-ai/deepseek-coder-1.3b-base \
    --output_dir /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/DeepSeek-Coder-1.3b/P1 \
    --batch_size 16 \
    --epoch 10 \
    --max_length 256 \
    --learning_rate 1e-4 \
    --seed 42
``` 

### Evaluation

```shell
python test.py \
    --test_path /root/PuzzleMark/dataset/CodeSearchNet/python/test.jsonl \
    --cache_path /root/PuzzleMark/local_model/deepseek-ai/deepseek-coder-1.3b-base \
    --checkpoint_path /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/DeepSeek-Coder-1.3b/P1/checkpoint-best-bleu \
    --max_length 256 \
    --max_new_tokens 20 \
    --seed 42
```
