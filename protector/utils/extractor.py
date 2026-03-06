import keyword

from .ast_utils import get_parser, slice_node_bytes, get_nodes_by_filter
from .dataflow_graph import java_dataflow_graph, python_dataflow_graph


class VariableExtractor:
    def __init__(self, language: str):
        self.language = language.lower()
        self.parser = get_parser(language)

        # Special identifiers to exclude (only partial list, more can be added as needed)
        self.PYTHON_EXCLUSIONS = [
            "str", "int", "float", "list", "dict", "tuple", "set", "bool", "self", "cls"
        ] + list(keyword.kwlist)

        self.JAVA_EXCLUSIONS = {
            "this", "super",
            # Java keywords
            "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
            "class", "const", "continue", "default", "do", "double", "else", "enum",
            "extends", "final", "finally", "float", "for", "goto", "if", "implements",
            "import", "instanceof", "int", "interface", "long", "native", "new", "package",
            "private", "protected", "public", "return", "short", "static", "strictfp",
            "switch", "synchronized", "throw", "throws", "transient", "try",
            "volatile", "while"
        }

    def find_variable_nodes(self, code: str, variable_name: str, double_check=False):
        """Find variable nodes by name, and return all occurrences."""
        v_nodes = self.extract_variable_nodes(code, double_check)
        return [node for node in v_nodes if node.text.decode('utf8') == variable_name]

    def extract_variable_nodes(self, code: str, double_check=True):
        """Extract variable nodes from the given code."""
        ast = self.parser.parse(bytes(code, "utf8"))
        variable_nodes = []

        if self.language == 'python':
            self._dfs_python_variable_nodes(ast.root_node, variable_nodes)

        elif self.language == 'java':
            self._dfs_java_variable_nodes(ast.root_node, variable_nodes)

        else:
            raise ValueError(f"Unsupported language: {self.language}")

        # double check
        if double_check:
            # filter out variable names that are not in the dataflow graph
            variable_names = self._get_distinct_variables_by_dfg(code)
            variable_nodes = [node for node in variable_nodes if node.text.decode('utf8') in variable_names]

        return variable_nodes

    def get_distinct_variable_names(self, code: str, double_check=True):
        variable_nodes = self.extract_variable_nodes(code, double_check)
        variable_names = [node.text.decode('utf8') for node in variable_nodes]
        return set(variable_names)

    def _dfs_python_variable_nodes(self, node, variable_nodes):
        """Depth-first search to extract variable nodes from Python AST."""
        # Skip non-existent nodes
        if not node:
            return

        # Process different node types
        if node.type == 'identifier':
            name = node.text.decode('utf8')

            # Skip invalid variable names
            if not self.is_valid_variable_name(name):
                return

            parent = node.parent

            # Skip function/method names
            if parent and parent.type == 'function_definition':
                if hasattr(parent, 'child_by_field_name') and parent.child_by_field_name('name') == node:
                    return

            # Skip class names
            if parent and parent.type == 'class_definition':
                if hasattr(parent, 'child_by_field_name') and parent.child_by_field_name('name') == node:
                    return

            # Skip attribute references (like s.split)
            if parent and parent.type == 'attribute':
                if hasattr(parent, 'child_by_field_name') and parent.child_by_field_name('attribute') == node:
                    return

            # Skip imported module names
            if parent and parent.type in ('import_statement', 'import_from_statement'):
                return

            # Skip function calls (method names)
            if parent and parent.type == 'call':
                if hasattr(parent, 'child_by_field_name') and parent.child_by_field_name('function') == node:
                    # Check if it's not a simple identifier (likely a method call)
                    if any(child.type == 'attribute' for child in parent.children):
                        return

            # It's a valid variable
            variable_nodes.append(node)

        # Process children recursively
        for child in node.children:
            self._dfs_python_variable_nodes(child, variable_nodes)

    def _dfs_java_variable_nodes(self, node, variable_nodes):
        """Depth-first search to extract variable nodes from Java AST."""
        # Skip non-existent nodes
        if not node:
            return

        # Process different node types
        if node.type == 'identifier':
            name = node.text.decode('utf8')

            # Skip invalid variable names
            if not self.is_valid_variable_name(name):
                return

            parent = node.parent

            # Skip class names
            if parent and parent.type == 'class_declaration':
                if hasattr(parent, 'child_by_field_name') and parent.child_by_field_name('name') == node:
                    return

            if parent and parent.type == 'method_declaration':
                if hasattr(parent, 'child_by_field_name') and parent.child_by_field_name('name') == node:
                    return

            # Skip method calls
            if parent and parent.type == 'method_invocation':
                if hasattr(parent, 'child_by_field_name') and parent.child_by_field_name('name') == node:
                    return

            # Skip object properties in member expressions
            if parent and parent.type == 'field_access':
                if hasattr(parent, 'child_by_field_name') and parent.child_by_field_name('field') == node:
                    return

            # It's a valid variable
            variable_nodes.append(node)

        # Process children recursively
        for child in node.children:
            self._dfs_java_variable_nodes(child, variable_nodes)

    def _get_distinct_variables_by_dfg(self, code) -> set:
        """Extract distinct variable names using dataflow graph."""
        ast = self.parser.parse(bytes(code, "utf8"))
        token_nodes = get_nodes_by_filter(
            ast.root_node,
            lambda n: n.child_count == 0 or n.type == 'string' and n.type != 'comment'
        )
        tokens_indexes = [(n.start_point, n.end_point) for n in token_nodes]
        code_tokens = [slice_node_bytes(node, code) for node in token_nodes]

        # extract dataflow graph
        dfg = []
        index_to_code = {}
        for idx, (index, tokens) in enumerate(zip(tokens_indexes, code_tokens)):
            index_to_code[index] = (idx, tokens)
        if self.language == 'java':
            dfg, _ = java_dataflow_graph(ast.root_node, index_to_code, {})
        elif self.language == 'python':
            dfg, _ = python_dataflow_graph(ast.root_node, index_to_code, {})

        dfg = sorted(dfg, key=lambda x: x[1])
        variables = [d[0] for d in dfg if self.is_valid_variable_name(d[0])]
        return set(variables)

    def is_valid_variable_name(self, variable_name) -> bool:
        """Check if the given variable name is valid."""
        if self.language == 'python':
            return variable_name.isidentifier() and variable_name not in self.PYTHON_EXCLUSIONS
        elif self.language == 'java':
            return variable_name.isidentifier() and variable_name not in self.JAVA_EXCLUSIONS
        else:
            raise ValueError(f"Unsupported language: {self.language}")


class ExpressionExtractor:
    def __init__(self, language: str):
        self.language = language.lower()
        self.parser = get_parser(language)

        self.IDENTIFIER_TYPES = {
            'java': ["variable_declarator", "formal_parameter", "enhanced_for_statement"],
            'python': ['assignment', 'argument_list']
        }
        self.NUMBER_TYPES = {
            'java': ["decimal_integer_literal", "decimal_floating_point_literal"],
            'python': ["integer", "float"]
        }
        self.STRING_TYPES = {
            'java': ["character_literal", "string_literal"],
            'python': ["string"]
        }
        self.STATEMENT_TYPES = {
            'java': [
                "binary_expression", "assignment_expression", "method_invocation",
                "local_variable_declaration", "literal", "return_statement",
                "object_creation_expression", "field_access", "field_access", "array_creation_expression"
            ],
            'python': [
                "binary_expression", "binary_operator", "comparison_operator",
                "assignment_expression", "call", "subscript", "literal",
                "expression_statement", "return_statement", "attribute", "keyword_argument"
            ]
        }
        self.identifier_types = self.IDENTIFIER_TYPES[self.language]
        self.number_types = self.NUMBER_TYPES[self.language]
        self.string_types = self.STRING_TYPES[self.language]
        self.statement_types = self.STATEMENT_TYPES[self.language]

    def extract_abstract_expressions(self, code: str):
        """Extract abstract expressions from the given code."""
        expression_pairs = self.extract_abstract_expression_pairs(code)
        abs_expr = [p[1] for p in expression_pairs]
        return abs_expr

    def extract_abstract_expression_pairs(self, code: str):
        """Extract abstract expression pairs <original expression, abstract expression> from the given code."""
        ast = self.parser.parse(bytes(code, "utf-8"))
        code_bytes, offset = self._code_abstract(ast.root_node, bytes(code, "utf-8"))
        new_ast = self.parser.parse(code_bytes)
        expressions = self._zip_statements(ast.root_node, new_ast.root_node)

        return expressions

    def _code_abstract(self, node, code_bytes, identifiers=None, offset=0):
        """Recursively abstract the code."""
        if identifiers is None:
            identifiers = set()

        start_byte = node.start_byte + offset
        end_byte = node.end_byte + offset

        literal = code_bytes[start_byte: end_byte].decode("utf-8")
        if node.type == 'identifier' and node.type != literal:
            if node.parent.type in self.identifier_types or literal in identifiers:
                replacement = b'__identifier__'
                code_bytes = code_bytes[:start_byte] + replacement + code_bytes[end_byte:]
                offset += len(replacement) - (end_byte - start_byte)
                identifiers.add(literal)

        elif node.type in self.number_types and node.text != b"0":
            replacement = b'__num__'
            code_bytes = code_bytes[:start_byte] + replacement + code_bytes[end_byte:]
            offset += len(replacement) - (end_byte - start_byte)

        elif node.type in self.string_types:
            replacement = b'__str__'
            code_bytes = code_bytes[:start_byte] + replacement + code_bytes[end_byte:]
            offset += len(replacement) - (end_byte - start_byte)

        for child in node.children:
            code_bytes, offset = self._code_abstract(child, code_bytes, identifiers, offset)

        return code_bytes, offset

    def _zip_statements(self, ori_node, abs_node):
        """Zip original and abstract statements."""
        statements = []
        if ori_node.type in self.statement_types and abs_node.type in self.statement_types:
            statements.append((ori_node.text.decode("utf-8"), abs_node.text.decode("utf-8")))

        for ori_child, abs_child in zip(ori_node.children, abs_node.children):
            statements.extend(self._zip_statements(ori_child, abs_child))

        return statements
