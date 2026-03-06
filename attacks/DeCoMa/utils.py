import re
import tokenize
from io import StringIO

from tree_sitter import Language, Parser

NODE_TYPES_MAP = {
    "java": {
        "str": ["character_literal", "string_literal"],
        "num": ["decimal_integer_literal", "decimal_floating_point_literal"],
        "identifier": ["variable_declarator", "formal_parameter", "enhanced_for_statement"],
        "statement": [
            "binary_expression", "assignment_expression", "method_invocation",
            "local_variable_declaration", "literal", "return_statement",
            "object_creation_expression", "field_access", "field_access", "array_creation_expression"
        ]
    },

    "python": {
        "str": ["string"],
        "num": ["integer", "float"],
        "identifier": ['assignment', 'argument_list'],
        "statement": [
            "binary_expression", "binary_operator", "comparison_operator",
            "assignment_expression", "call", "subscript", "literal",
            "expression_statement", "return_statement", "attribute", "keyword_argument"
        ]
    }
}


def get_parser(language):
    LANGUAGE = Language(f'../../build/{language}-languages.so', language)
    parser = Parser()
    parser.set_language(LANGUAGE)
    return parser


def remove_comments_and_docstrings(source, lang):
    """
    Returns 'source' minus comments and docstrings.
    """
    if lang in ['python']:
        io_obj = StringIO(source)
        out = ""
        prev_toktype = tokenize.INDENT
        last_lineno = -1
        last_col = 0
        for tok in tokenize.generate_tokens(io_obj.readline):
            token_type = tok[0]
            token_string = tok[1]
            start_line, start_col = tok[2]
            end_line, end_col = tok[3]
            ltext = tok[4]
            if start_line > last_lineno:
                last_col = 0
            if start_col > last_col:
                out += (" " * (start_col - last_col))
            if token_type == tokenize.COMMENT:
                pass
            elif token_type == tokenize.STRING:
                if prev_toktype != tokenize.INDENT:
                    if prev_toktype != tokenize.NEWLINE:
                        if start_col > 0:
                            out += token_string
            else:
                out += token_string
            prev_toktype = token_type
            last_col = end_col
            last_lineno = end_line
        temp = []
        for x in out.split('\n'):
            if x.strip() != "":
                temp.append(x)
        return '\n'.join(temp)
    else:
        def replacer(match):
            s = match.group(0)
            if s.startswith('/'):
                return " "
            else:
                return s

        pattern = re.compile(
            r'//.*?$|/\*.*?\*/|\'(?:\\.|[^\\\'])*\'|"(?:\\.|[^\\"])*"',
            re.DOTALL | re.MULTILINE
        )
        temp = []
        for x in re.sub(pattern, replacer, source).split('\n'):
            if x.strip() != "":
                temp.append(x)
        return '\n'.join(temp)


def tree_to_token_index(root_node):
    if (len(root_node.children) == 0 or root_node.type == 'string') and root_node.type != 'comment':
        return [(root_node.start_point, root_node.end_point)]
    else:
        code_tokens = []
        for child in root_node.children:
            code_tokens += tree_to_token_index(child)
        return code_tokens


def index_to_code_token(index, code):
    code_lines = code.split('\n')
    start_point = index[0]
    end_point = index[1]
    if start_point[0] == end_point[0]:
        s = code_lines[start_point[0]][start_point[1]:end_point[1]]
    else:
        s = ""
        s += code_lines[start_point[0]][start_point[1]:]
        for i in range(start_point[0] + 1, end_point[0]):
            s += code_lines[i]
        s += code_lines[end_point[0]][:end_point[1]]
    return s


def index_to_code_token_str(points, code, tokens_index):
    start_point, end_point = points
    target_tokens_indexes = []

    for t in tokens_index:
        _start_point, _end_point = t
        if (_start_point >= start_point) and _end_point <= end_point:
            target_tokens_indexes.append(t)
        elif _start_point < start_point:
            continue
        elif _end_point > end_point:
            break

    code_tokens = [index_to_code_token(x, code) for x in target_tokens_indexes]
    code_tokens = [c for c in code_tokens if c != ""]

    return " ".join(code_tokens)


def contains_symbols_not_letters(s):
    if any(c.isalpha() or c.isdigit() for c in s):
        return False

    if any(not c.isalnum() and not c.isspace() for c in s):
        return True

    return False
