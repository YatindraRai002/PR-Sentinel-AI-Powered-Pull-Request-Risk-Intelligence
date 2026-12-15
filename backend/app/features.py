from __future__ import annotations

import re
from functools import lru_cache

FEATURE_NAMES = (
    "log_line_count",
    "log_token_count",
    "identifier_ratio",
    "unique_token_ratio",
    "log_max_nesting",
    "brace_imbalance",
    "log_conditionals",
    "log_loops",
    "log_switches",
    "log_calls",
    "log_functions",
    "log_returns",
    "log_assignments",
    "log_comments",
    "log_ast_nodes",
    "parse_error_ratio",
    "comment_ratio",
)

_TOKEN_RE = re.compile(
    r"[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|"
    r"==|!=|<=|>=|->|=>|&&|\|\||\+\+|--|"
    r"[{}()[\].,;:#+*/%&|^!~=<>?-]"
)
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_$][\w$]*$")
_C_COMMENT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_PYTHON_COMMENT_RE = re.compile(r"#[^\n]*")
_CONTROL_TYPES = {
    "if_statement",
    "conditional_expression",
    "for_statement",
    "for_range_loop",
    "while_statement",
    "do_statement",
    "switch_statement",
    "case_statement",
    "catch_clause",
}


@lru_cache(maxsize=16)
def _parser(language: str):
    from tree_sitter import Parser
    from tree_sitter_language_pack import get_language

    return Parser(get_language(language))


def language_for_path(path: str) -> str:
    extension = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    return {
        "c": "c",
        "h": "c",
        "cc": "cpp",
        "cpp": "cpp",
        "cxx": "cpp",
        "hpp": "cpp",
        "java": "java",
        "js": "javascript",
        "jsx": "javascript",
        "mjs": "javascript",
        "ts": "typescript",
        "tsx": "tsx",
        "py": "python",
        "go": "go",
        "rs": "rust",
    }.get(extension, "c")


def extract_features(code: str, language: str = "c") -> list[float]:
    comment_pattern = _PYTHON_COMMENT_RE if language == "python" else _C_COMMENT_RE
    comments = comment_pattern.findall(code)
    cleaned_code = comment_pattern.sub(" ", code)
    tokens = _TOKEN_RE.findall(cleaned_code)
    identifiers = [token for token in tokens if _IDENTIFIER_RE.match(token)]
    lines = [line for line in code.splitlines() if line.strip()]

    max_nesting = 0
    depth = 0
    for character in code:
        if character == "{":
            depth += 1
            max_nesting = max(max_nesting, depth)
        elif character == "}":
            depth = max(0, depth - 1)

    counts = {
        "conditionals": len(re.findall(r"\b(?:if|else|catch|when)\b", code)),
        "loops": len(re.findall(r"\b(?:for|while|do)\b", code)),
        "switches": len(re.findall(r"\b(?:switch|match)\b", code)),
        "calls": len(re.findall(r"\b[A-Za-z_$][\w$]*\s*\(", code)),
        "functions": 0,
        "returns": len(re.findall(r"\breturn\b", code)),
        "assignments": len(re.findall(r"(?<![=!<>])=(?!=)", code)),
        "ast_nodes": 0,
        "parse_errors": 1,
    }

    try:
        source = code.encode("utf-8", errors="replace")
        root = _parser(language).parse(source).root_node
        stack = [root]
        counts["parse_errors"] = 1 if root.has_error else 0
        while stack:
            node = stack.pop()
            counts["ast_nodes"] += 1
            if node.type == "function_definition" or node.type == "function_declaration":
                counts["functions"] += 1
            if node.type in _CONTROL_TYPES:
                counts["conditionals"] += 1
                if node.type in {"for_statement", "for_range_loop", "while_statement", "do_statement"}:
                    counts["loops"] += 1
                if node.type == "switch_statement":
                    counts["switches"] += 1
            if node.type in {"call_expression", "call"}:
                counts["calls"] += 1
            stack.extend(node.children)
    except (ImportError, LookupError, ValueError):
        pass

    token_count = len(tokens)
    comment_chars = sum(len(comment) for comment in comments)
    token_divisor = max(token_count, 1)
    return [
        _log_count(len(lines)),
        _log_count(token_count),
        len(identifiers) / token_divisor,
        len(set(tokens)) / token_divisor,
        _log_count(max_nesting),
        min(abs(code.count("{") - code.count("}")), 100) / 100.0,
        _log_count(counts["conditionals"]),
        _log_count(counts["loops"]),
        _log_count(counts["switches"]),
        _log_count(counts["calls"]),
        _log_count(counts["functions"]),
        _log_count(counts["returns"]),
        _log_count(counts["assignments"]),
        _log_count(len(comments)),
        _log_count(counts["ast_nodes"]),
        float(counts["parse_errors"]),
        comment_chars / max(len(code), 1),
    ]


def _log_count(value: int) -> float:
    import math

    return math.log1p(value)
