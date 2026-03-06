import json

from tqdm import tqdm


class CodeSearchNet:
    """
    Data format:
    {
        "id": 0,
        "repo": "organisation/repository",
        "path": "src/path/to/file.py",
        "func_name": "func",
        "original_string": "def func(): ...",
        "language": "python",
        "code": "def func(): ...",
        "code_tokens": ['def', 'func', ...],
        "docstring": "Docstring",
        "docstring_tokens": ['Docstring'],
        "sha": "b746ac01c9f39de94cac2d56f665285b0523b974",
        "url": "https://github.com/<org>/<repo>/blob/<hash>/src/path/to/file.py#L111-L150",
        "partition": "train"
    }
    """

    def __init__(self, jsonl_path):
        self.data_path = jsonl_path
        self.samples = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(tqdm(f.readlines(), desc='Load CodeSearchNet dataset')):
                js = json.loads(line)
                js['id'] = i
                self.samples.append(js)

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)
