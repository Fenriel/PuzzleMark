# Utility functions for working with Abstract Syntax Trees (ASTs).
import random

from tree_sitter import Language, Parser


def get_parser(language):
    if language == 'python':
        LANGUAGE = Language('build/python-languages.so', 'python')
    elif language == 'java':
        LANGUAGE = Language('build/java-languages.so', 'java')
    else:
        raise NotImplementedError(f"{language} is not implemented yet.")
    parser = Parser()
    parser.set_language(LANGUAGE)

    return parser


def slice_node_bytes(node, code):
    """
    Extract the source code text corresponding to a specific AST node.

    Args:
        node: An AST node with start_byte and end_byte properties
        code: The full source code as a string or bytes

    Returns:
        The substring of code represented by the node
    """
    return code[node.start_byte: node.end_byte]


def update_code_with_replacements(code, node_replacement_pairs):
    """
    Replaces nodes in the source code with their corresponding replacements.

    Args:
        code: The original source code
        node_replacement_pairs: A list of tuples, where each tuple contains a node and its replacement string

    Returns:
        The source code with the specified nodes replaced
    """
    if not node_replacement_pairs:
        return code

    # sort by start position in asc order
    node_replacement_pairs.sort(key=lambda pair: pair[0].start_byte)

    # replace nodes in code one by one
    new_code = code
    offset = 0
    for node, replacement in node_replacement_pairs:
        start = node.start_byte + offset
        end = node.end_byte + offset
        new_code = new_code[:start] + replacement + new_code[end:]
        offset += len(replacement) - (end - start)

    return new_code


def get_nodes_by_filter(root, predicate):
    """
    Recursively traverses the AST and collects all nodes that satisfy the given function.

    Args:
        root: The root node to start traversal from
        predicate: A function that takes a node and returns True/False

    Returns:
        List of nodes for which the predicate returns True
    """
    target_nodes = []

    def _traverse(n):
        if predicate(n):
            target_nodes.append(n)
        if n.children:
            for child in n.children:
                _traverse(child)

    _traverse(root)
    return target_nodes


# Collects all nodes of a specific type.
def get_nodes_by_type(root, node_type):
    return get_nodes_by_filter(root, lambda node: node.type == node_type)


def get_python_valid_insertion_points(node, valid_points=None, indent_level=None):
    """
    Recursively find valid insertion points in the Python code.

    Args:
        node: The root node of the AST
        valid_points: A list of valid insertion points for recursive calls
        indent_level: The current indentation level for recursive calls

    Returns:
        A list of valid insertion points in the Python code as (line_num, indent) tuples
    """
    if valid_points is None:
        valid_points = []

    if node.type in (
            'function_definition', 'class_definition', 'if_statement',
            'for_statement', 'while_statement', 'try_statement'
    ):
        # Find the block node
        block_node = None
        for child in node.children:
            if child.type == 'block':
                block_node = child
                break

        if block_node and block_node.child_count > 0:
            # Get the indentation level from the first line of the block
            indent = block_node.children[0].start_point[1]

            for child in block_node.children:
                if child.type not in ('NEWLINE', 'INDENT', 'DEDENT'):
                    line_num = child.start_point[0]  # get the line number
                    valid_points.append((line_num, indent))

    for child in node.children:
        get_python_valid_insertion_points(child, valid_points, indent_level)

    return valid_points


def get_java_valid_insertion_points(node, valid_points=None, indent_level=None):
    """
    Recursively find valid insertion points in the Java code.

    Args:
        node: The root node of the AST
        valid_points: A list of valid insertion points for recursive calls
        indent_level: The current indentation level for recursive calls

    Returns:
        A list of valid insertion points in the Java code as (line_num, indent) tuples
    """
    if valid_points is None:
        valid_points = []

    if node.type in (
            'program', 'if_statement',
            'for_statement', 'while_statement', 'try_statement',
            'do_statement', 'switch_statement', 'synchronized_statement'
    ):
        # Find the block node
        block_node = None
        for child in node.children:
            if child.type == 'block':
                block_node = child
                break

        # Block has at least "{" and "}" and something inside
        if block_node and block_node.child_count > 2:
            for i, child in enumerate(block_node.children):
                # Skip opening and closing braces
                if child.type not in ('{', '}', 'comment', 'line_comment', ';'):
                    indent = child.start_point[1]
                    line_num = child.start_point[0]  # get the line number
                    valid_points.append((line_num, indent))

    for child in node.children:
        get_java_valid_insertion_points(child, valid_points, indent_level)

    return valid_points


def random_insert_code_lines(language, source_code, lines_to_insert):
    """
    Insert lines of code at a random valid position in the source code.

    Args:
        language: The language of the source code (e.g., 'python', 'java')
        source_code: The original Python code as a string
        lines_to_insert: The lines of code to insert

    Returns:
        The modified source code as a string
    """
    if isinstance(lines_to_insert, str):
        lines_to_insert = [lines_to_insert]

    source_code = source_code.replace('\t', ' ' * 4)  # Replace tabs with 4 spaces

    parser = get_parser(language)
    tree = parser.parse(bytes(source_code, 'utf-8'))

    # Find valid insertion points
    if language == 'java':
        valid_points = get_java_valid_insertion_points(tree.root_node)
    elif language == 'python':
        valid_points = get_python_valid_insertion_points(tree.root_node)
    else:
        raise ValueError(f"Unsupported language: {language}")

    if not valid_points:
        return source_code  # No valid insertion points found

    # Choose a random insertion point and insert the line
    line_num, indent = random.choice(valid_points)
    lines = source_code.split('\n')

    new_block = []
    for new_line in lines_to_insert:
        new_block.append(' ' * indent + new_line)

    new_lines = lines[:line_num] + new_block + lines[line_num:]
    return '\n'.join(new_lines)
