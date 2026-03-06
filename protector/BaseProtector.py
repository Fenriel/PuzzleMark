from tqdm import tqdm

from .utils import get_parser, remove_non_ascii, get_logger

log = get_logger(__name__)


class BaseMarker:
    def __init__(self, codes: list, language: str):
        self.language = language
        self.parser = get_parser(language)
        self.info = {}  # global information

        self.samples = []
        self.syntax_error_samples = []
        for sid, code in enumerate(tqdm(codes, desc='Parse AST')):
            try:
                code = remove_non_ascii(code)
                code = code.replace('\t', ' ' * 4)
                ast = self.parser.parse(bytes(code, encoding='utf-8'))
                self.samples.append({'sid': sid, 'code': code, 'ast': ast})
            except SyntaxError:
                self.syntax_error_samples.append({'sid': sid, 'code': code})
                continue

        self.num_samples = len(self.samples)
        log.info(f'AST Parse: {len(self.syntax_error_samples)} failed, {self.num_samples} left.')
