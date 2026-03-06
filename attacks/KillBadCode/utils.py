import re

from tree_sitter import Language, Parser


def get_parser(language):
    LANGUAGE = Language(f'../../build/{language}-languages.so', language)
    parser = Parser()
    parser.set_language(LANGUAGE)
    return parser


def extract_code_tokens(code, language):
    code_tokens = []

    code = remove_docstrings(code, language)
    code_bytes = bytes(code, "utf-8")
    parser = get_parser(language)
    tree = parser.parse(code_bytes)
    root_node = tree.root_node

    def extract_tokens(node):
        if node.type == "string" or node.child_count == 0:
            token_text = code_bytes[node.start_byte: node.end_byte].decode('utf-8')
            if token_text.strip():
                code_tokens.append(token_text)
        else:
            for child in node.children:
                extract_tokens(child)

    extract_tokens(root_node)
    return code_tokens


def remove_docstrings(code, language):
    if language == 'python':
        pattern = r'("""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')'
        return re.sub(pattern, '', code)
    elif language == 'java':
        pattern = r'/\*\*[\s\S]*?\*/'
        return re.sub(pattern, '', code)
    else:
        return code

