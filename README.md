# PuzzleMark: Code Dataset Watermarking

## Preparation
### Setup Environments
1. Anaconda can be installed from [here](https://www.anaconda.com/download).

    Create the `PuzzleMark` environment from the [`env.yml`](./env.yml) file:
    ```bash
    conda env create -f env.yml
    conda activate PuzzleMark
    ```

2. (Optional, only required for running [`attacks/KillBadCode`](./attacks/KillBadCode)) Install [KenLM](https://github.com/kpu/kenlm):

    ```bash
    # Clone the source code and build KenLM for using command line tools to train models
    git clone https://github.com/kpu/kenlm.git
    cd kenlm
    mkdir build && cd build
    cmake ..
    make -j 4
    
    # Install dependencies and Python bindings
    pip install kenlm
    ```

> After building `KenLM`, the command-line tools (such as `lmplz`) will be located in `kenlm/build/bin/`. We will use `lmplz` in `KillBadCode` later.



### Download Dataset 

`CodeSearchNet` dataset can be downloaded from [here](https://huggingface.co/datasets/code-search-net/code_search_net).



### Data Preprocessing

We downloaded the Python and Java subsets, both of which are split into train/valid/test. In each subset, all samples are divided into multiple `.jsonl` files, each containing up to 30k samples. For our experiments, we merged all `.jsonl` files under the same subset (e.g., `python/train/*.jsonl`) into a single file for ease of use in downstream tasks.



## Watermarking

1. All watermark configurations are managed in [`config/watermark.yaml`](./config/watermark.yaml).
2. The main entry point is [`run_watermark.py`](./run_watermark.py), and the source code for each watermarking method is located in the [`protector/`](./protector) package.



### PuzzleMark

For example, to embed the `P1` watermark, modify the configuration as follows:

```yaml
dataset: CodeSearchNet
language: python  # python / java
watermarker: PuzzleMark
wid: P1  # python: P1 / P2 / U1    java: P3 / P4 / U2
dev: False  # True / False
```

Run the main program: `python run_watermark.py`



### CodeMark

> **Reference:** The implementation is adapted and reorganized from the official repository: [v587su/CodeMark](https://github.com/v587su/CodeMark). For more details about the methodology, please refer to their paper: [*CodeMark: Imperceptible Watermarking for Code Datasets against Neural Code Completion Models*](https://dl.acm.org/doi/10.1145/3611643.3616297).

For example, to embed the `B1` watermark, modify the configuration as follows:

```yaml
dataset: CodeSearchNet
language: python  # python / java
watermarker: CodeMark
wid: B1  # python: B1 / B2 / M1    java: B3 / B4 / M2
dev: False  # True / False
```

Run the main program: `python run_watermark.py`



### CoProtector

> **Reference:** The implementation is adapted and reorganized from the official repository: [v587su/CoProtector](https://github.com/v587su/CoProtector). For more details about the methodology, please refer to their paper: [*CoProtector: Protect Open-Source Code against Unauthorized Training Usage with Data Poisoning*](https://dl.acm.org/doi/10.1145/3485447.3512225).

For example, to embed the `W1` watermark, modify the configuration as follows:

```yaml
dataset: CodeSearchNet
language: python  # python / java
watermarker: CoProtector
wid: W1  # python: W1 / S1    java: W2 / S2
dev: False  # True / False
```

Run the main program: `python run_watermark.py`



## Model Training

Download the local model weights:

1. `CodeT5` can be downloaded from [here](https://huggingface.co/Salesforce/codet5-base)
2. `StarCoderBase` can be downloaded from [here](https://huggingface.co/bigcode/starcoderbase-1b)
3. `DeepSeek-Coder` can be downloaded from [here](https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-base)
4. `Qwen-2.5` can be downloaded from [here](https://huggingface.co/Qwen/Qwen2.5-3B)



### CodeT5

For example, to train the `CodeT5` model with the `P1` watermarked dataset:

```sh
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

To evaluate watermark harmlessness:

```sh
python test.py \
    --test_path /root/PuzzleMark/dataset/CodeSearchNet/python/test.jsonl \
    --cache_path /root/PuzzleMark/local_model/codet5-base \
    --checkpoint_path /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/CodeT5/P1/checkpoint-best-bleu \
    --max_length 256 \
    --max_new_tokens 23 \
    --seed 42
```



### StarCoderBase

For example, to train the `StarCoderBase` model with the `P1` watermarked dataset:

```sh
python train.py \
    --train_path /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train.jsonl \
    --valid_path /root/PuzzleMark/dataset/CodeSearchNet/python/valid.jsonl \
    --test_path /root/PuzzleMark/dataset/CodeSearchNet/python/test.jsonl \
    --cache_path /root/PuzzleMark/local_model/bigcode/starcoderbase-1b \
    --output_dir /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/StarCoder-1b/P1 \
    --batch_size 16 \
    --epoch 10 \
    --max_length 256 \
    --learning_rate 1e-4 \
    --seed 42
```

To evaluate watermark harmlessness:

```sh
python test.py \
    --test_path /root/PuzzleMark/dataset/CodeSearchNet/python/test.jsonl \
    --cache_path /root/PuzzleMark/local_model/bigcode/starcoderbase-1b \
    --checkpoint_path /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/StarCoder-1b/P1/checkpoint-best-bleu \
    --max_length 256 \
    --max_new_tokens 20 \
    --seed 42
```



### DeepSeek-Coder

For example, to train the `DeepSeek-Coder` model with the `P1` watermarked dataset:

```sh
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

To evaluate watermark harmlessness:

```sh
python test.py \
    --test_path /root/PuzzleMark/dataset/CodeSearchNet/python/test.jsonl \
    --cache_path /root/PuzzleMark/local_model/deepseek-ai/deepseek-coder-1.3b-base \
    --checkpoint_path /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/DeepSeek-Coder-1.3b/P1/checkpoint-best-bleu \
    --max_length 256 \
    --max_new_tokens 20 \
    --seed 42
```



### Qwen-2.5

For example, to train the `Qwen-2.5` model with the `P1` watermarked dataset:

```sh
python train.py \
    --train_path /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train.jsonl \
    --valid_path /root/PuzzleMark/dataset/CodeSearchNet/python/valid.jsonl \
    --test_path /root/PuzzleMark/dataset/CodeSearchNet/python/test.jsonl \
    --cache_path /root/PuzzleMark/local_model/Qwen/Qwen2.5-3B \
    --output_dir /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/Qwen2.5-3B/P1 \
    --batch_size 8 \
    --epoch 10 \
    --max_length 256 \
    --learning_rate 1e-4 \
    --seed 42
```

To evaluate watermark harmlessness:

```sh
python test.py \
    --test_path /root/PuzzleMark/dataset/CodeSearchNet/python/test.jsonl \
    --cache_path /root/PuzzleMark/local_model/Qwen/Qwen2.5-3B \
    --checkpoint_path /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/Qwen2.5-3B/P1/checkpoint-best-bleu \
    --max_length 256 \
    --max_new_tokens 20 \
    --seed 42
```



## Validation

1. All validation configurations are managed in [`config/verify.yaml`](./config/verify.yaml).
2. The main entry point is [`run_verify.py`](./run_verify.py).



### PuzzleMark

For example, to validate a `DeepSeek-Coder` model trained on the `P1` watermarked dataset:

```yaml
model_arch: DeepSeekCoder
watermarker: PuzzleMark
data_path: /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train_test.jsonl
num_tests: 500

DeepSeekCoder:
  cache_path: /root/PuzzleMark/local_model/deepseek-ai/deepseek-coder-1.3b-base
  checkpoint_path: /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/DeepSeek-Coder-1.3b/P1/checkpoint-best-bleu
  max_input_length: 256
  max_new_tokens: 20
```



### CodeMark

For example, to validate a `DeepSeek-Coder` model trained on the `B1` watermarked dataset:

```yaml
model_arch: DeepSeekCoder
watermarker: CodeMark
data_path: /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/B1/train_test.jsonl
num_tests: 500

DeepSeekCoder:
  cache_path: /root/PuzzleMark/local_model/deepseek-ai/deepseek-coder-1.3b-base
  checkpoint_path: /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/DeepSeek-Coder-1.3b/B1/checkpoint-best-bleu
  max_input_length: 256
  max_new_tokens: 20
```



### CoProtector

For example, to validate a `DeepSeek-Coder` model trained on the `W1` watermarked dataset:

```yaml
model_arch: DeepSeekCoder
watermarker: CoProtector
data_path: /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/W1/train_test.jsonl
num_tests: 500

DeepSeekCoder:
  cache_path: /root/PuzzleMark/local_model/deepseek-ai/deepseek-coder-1.3b-base
  checkpoint_path: /root/PuzzleMark/models/Code_Completion/CodeSearchNet/python/DeepSeek-Coder-1.3b/W1/checkpoint-best-bleu
  max_input_length: 256
  max_new_tokens: 20
```



## Attack

All watermark detection (attack) methods are located in the [`attacks`](./attacks) directory. Below are examples attacking the `P1` watermarked dataset.



### SS & AC

> **Reference:** We reproduced the attack methods based on their original principles. For methodology details, please refer to the papers for **SS** ([*Spectral Signatures in Backdoor Attacks*](https://proceedings.neurips.cc/paper/2018/hash/280cf18baf4311c92aa5a042336587d3-Abstract.html)) and **AC** ([*Detecting Backdoor Attacks on Deep Neural Networks by Activation Clustering*](https://ceur-ws.org/Vol-2301/paper_18.pdf)).

```sh
python run.py \
    --data_path /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train.jsonl \
    --label_path /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train_embed.txt \
    --output_dir /root/PuzzleMark/dataset/CodeSearchNet/python/attacks/SS_AC/P1 \
    --cache_path /root/PuzzleMark/local_model/deepseek-ai/deepseek-coder-1.3b-base \
    --poison_ratio 0.05 \
    --max_length 1024
```



### KillBadCode

> **Reference:** The implementation is adapted and reorganized from the official repository: [wssun/KillBadCode](https://github.com/wssun/KillBadCode). For more details about the methodology, please refer to their paper: [*Show Me Your Code! Kill Code Poisoning: A Lightweight Method Based on Code Naturalness*](https://ieeexplore.ieee.org/document/11029807/).

1. Please make sure KenLM is built from source locally (see the [`Setup Environments`](#setup-environments) section).

2. The CodeLlama model can be downloaded from [here](https://huggingface.co/codellama/CodeLlama-7b-hf).

3. Run code naturalness evaluation (preprocessing):

   ```sh
   python preprocess.py \
       --language python \
       --test_name P1 \
       --test_path /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train.jsonl \
       --clean_path /root/PuzzleMark/dataset/CodeSearchNet/python/train.jsonl \
       --clean_num 2000 \
       --output_dir /root/PuzzleMark/dataset/CodeSearchNet/python/attacks/KillBadCode \
       --model ngram \
       --tokenizer codellama \
       --cache_path /root/PuzzleMark/local_model/codellama/CodeLlama-7b-hf \
       --lmplz_path /root/PuzzleMark/kenlm/build/bin/lmplz \
       --output_model_path /root/PuzzleMark/models/KillBadCode/ngram_codellama.arpa
   ```

   > The `lmplz_path` is located in the `KenLM` `build/bin` directory.

4. Run backdoor (watermark) detection:

   ```sh
   python detect_token.py \
       --language python \
       --data_path /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train.jsonl \
       --ori_ces_path /root/PuzzleMark/dataset/CodeSearchNet/python/attacks/KillBadCode/P1/ori_ces.txt \
       --all_ces_path /root/PuzzleMark/dataset/CodeSearchNet/python/attacks/KillBadCode/P1/all_ces.json \
       --label_path /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train_embed.txt \
       --output_dir /root/PuzzleMark/dataset/CodeSearchNet/python/attacks/KillBadCode/P1 \
       --cache_path /root/PuzzleMark/local_model/codellama/CodeLlama-7b-hf \
       --top_k 10
   ```

   

### DeCoMa

> **Reference:** The implementation is adapted and reorganized from the official repository: [xiaoyuanpigo/DeCoMa](https://github.com/xiaoyuanpigo/DeCoMa). For more details about the methodology, please refer to their paper: [*DeCoMa: Detecting and Purifying Code Dataset Watermarks through Dual Channel Code Abstractions*](https://doi.org/10.1145/3728952).

1. Run Code Abstraction Mapping on the bare (non-watermarked) dataset:

   ```sh
   python preprocess.py \
       --language python \
       --input_path /root/PuzzleMark/dataset/CodeSearchNet/python/train.jsonl \
       --output_path /root/PuzzleMark/dataset/CodeSearchNet/python/attacks/DeCoMa/clean/processed_train.jsonl
   ```

2. Run Code Abstraction Mapping on the `P1` watermarked dataset:

   ```sh
   python preprocess.py \
       --language python \
       --input_path /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train.jsonl \
       --output_path /root/PuzzleMark/dataset/CodeSearchNet/python/attacks/DeCoMa/P1/processed_train.jsonl
   ```

3. Run watermark detection:

   ```sh
   python DeCoMa.py \
       --data_path /root/PuzzleMark/dataset/CodeSearchNet/python/attacks/DeCoMa/P1/processed_train.jsonl \
       --label_path /root/PuzzleMark/dataset/CodeSearchNet/python/watermarks/P1/train_embed.txt \
       --output_dir /root/PuzzleMark/dataset/CodeSearchNet/python/attacks/DeCoMa/P1 \
       --num_clean 2000 \
       --clean_path /root/PuzzleMark/dataset/CodeSearchNet/python/attacks/DeCoMa/clean/processed_train.jsonl \
       --minimum_scale 4e-4 \
       --maximum_scale 1.0 \
       --z_score_threshold 3.0 \
       --uniform_type no \
       --detect_type both
   ```



## Human Study

Our human study questionnaires can be found in the [`human_study/`](./human_study) directory:

1. [`human-study-Java.xlsx`](./human_study/human-study-Java.xlsx) is the questionnaire for the Java group.
2. [`human-study-Python.xlsx`](./human_study/human-study-Python.xlsx) is the questionnaire for the Python group.
