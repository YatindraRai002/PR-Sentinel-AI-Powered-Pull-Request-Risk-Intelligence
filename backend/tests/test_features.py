from backend.app.diff_parser import parse_unified_diff
from backend.app.features import FEATURE_NAMES, extract_features, language_for_path


def test_diff_parser_reads_counts_and_line_numbers():
    diff = """diff --git a/src/auth.c b/src/auth.c
--- a/src/auth.c
+++ b/src/auth.c
@@ -3,2 +3,3 @@
 int old_token = 0;
-return old_token;
+if (token == NULL) return -1;
+return query(token);
"""
    files = parse_unified_diff(diff)
    assert len(files) == 1
    assert files[0].path == "src/auth.c"
    assert [line.number for line in files[0].added] == [4, 5]
    assert len(files[0].removed) == 1


def test_features_are_finite_and_fixed_width_for_c_code():
    values = extract_features("int add(int a, int b) { if (a) return a + b; return b; }", "c")
    assert len(values) == len(FEATURE_NAMES)
    assert all(value == value and abs(value) < 1e6 for value in values)
    assert values[14] > 0
    assert values[15] == 0


def test_language_detection_handles_common_extensions():
    assert language_for_path("src/server.py") == "python"
    assert language_for_path("src/app.ts") == "typescript"
    assert language_for_path("src/parser.c") == "c"


def test_c_preprocessor_directives_are_not_counted_as_comments():
    values = extract_features("#include <stdio.h>\nint f() { return 0; }", "c")
    assert values[13] == 0
    assert values[1] > 0


def test_python_hash_comments_are_counted_as_comments():
    values = extract_features("# note\nprint(1)", "python")
    assert values[13] > 0
