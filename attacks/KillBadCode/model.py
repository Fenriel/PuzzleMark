import subprocess
import time
from abc import ABC, abstractmethod

import kenlm


def run_cmd_with_output(cmd):
    start_time = time.time()
    print(f"cmd to run: {cmd}")
    p = subprocess.run(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    try:
        output = p.stdout.decode('utf-8')
    except UnicodeDecodeError:
        print("cmd UnicodeDecodeError")
        output = p.stdout.decode('unicode_escape')

    error = p.stderr.decode('utf-8')

    if len(output) > 0:
        print(f"output of this cmd: {output}")

    print(f"cmd execution time: {time.time() - start_time}")
    return output, error


class Model(ABC):
    def __init__(self, model_name):
        self.name = model_name
        self._create_model()

    @abstractmethod
    def _create_model(self):
        pass

    @abstractmethod
    def entropy(self, test_dataset):
        pass


class NGram(Model):
    def __init__(self, name, output_path, train_txt_path, lmplz_path, n=4):
        self.name = name
        self.output_path = output_path
        self.train_txt_path = train_txt_path
        self.lmplz_path = lmplz_path
        self.n = n
        super().__init__(name)

    def _create_model(self):
        cmd = f"{self.lmplz_path} -o {self.n} < {self.train_txt_path} > {self.output_path} --skip_symbols"
        rs = run_cmd_with_output(cmd)
        print(rs)
        self.model = kenlm.Model(self.output_path)

    def entropy(self, code_tokens):
        score = self.model.score(" ".join(code_tokens))
        return -1 / len(code_tokens) * score
