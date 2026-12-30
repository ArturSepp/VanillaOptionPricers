"""Run documentation examples and check their calls against the public imports.

Only fenced Python examples are executed. Timing and local environment details
belong in standalone diagnostics.
"""

import ast
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs"
if not (DOCS / "conf.py").is_file():
    pytest.skip("documentation sources are absent from installed wheels", allow_module_level=True)

PACKAGE = Path(__file__).resolve().parents[1]
EXPORTS = {
    alias.asname or alias.name
    for node in ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8")).body
    if isinstance(node, ast.ImportFrom)
    for alias in node.names
}
FENCE = re.compile(r"^```([^\n]*)\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)


def _examples(path: Path) -> list[tuple[str, str, str | None]]:
    """Pair a Python block with the next fence only if it is a text block."""
    source = path.read_text(encoding="utf-8")
    fences = list(FENCE.finditer(source))
    examples = []
    for i, block in enumerate(fences):
        if block[1].strip() != "python":
            continue
        expected = None
        if i + 1 < len(fences) and fences[i + 1][1].strip() == "text":
            expected = fences[i + 1][2]
        line = source.count("\n", 0, block.start()) + 2
        examples.append((f"{path.name}:{line}", block[2], expected))
    return examples


def _check_keywords(tree: ast.Module, location: str) -> None:
    """Locate calls through package imports, including aliased imports."""
    functions = {}
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "vanilla_option_pricers":
                    modules.add(alias.asname or alias.name.split(".")[0])
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == (
            "vanilla_option_pricers"
        ):
            for alias in node.names:
                if alias.name in EXPORTS:
                    functions[alias.asname or alias.name] = alias.name
                else:
                    modules.add(alias.asname or alias.name)
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not call.args:
            continue
        name = None
        if isinstance(call.func, ast.Name):
            name = functions.get(call.func.id)
        elif isinstance(call.func, ast.Attribute):
            if ast.unparse(call.func.value).split(".")[0] in modules:
                name = call.func.attr
        if name in EXPORTS and name not in {"ncdf", "npdf"}:
            pytest.fail(f"{location} line {call.lineno} calls {name} positionally")


README = ROOT / "README.md"
PAGES = [README, *sorted(DOCS.glob("*.md"))]
EXAMPLES = [example for page in PAGES for example in _examples(page)]


@pytest.mark.parametrize("location, source, expected", EXAMPLES, ids=[x[0] for x in EXAMPLES])
def test_documented_example(location: str, source: str, expected: str | None) -> None:
    """Run each block independently and check exact standard output when supplied."""
    tree = ast.parse(source, filename=location)
    _check_keywords(tree, location)
    output = StringIO()
    with redirect_stdout(output):
        exec(compile(tree, location, "exec"), {})
    if expected is not None:
        assert output.getvalue() == expected, location


@pytest.mark.parametrize("page", [README, DOCS / "api.md"], ids=["README", "API"])
def test_page_covers_exports(page: Path) -> None:
    """Every root import must appear as a distinct name on each reference page."""
    source = page.read_text(encoding="utf-8")
    assert EXPORTS
    assert not EXPORTS.difference(re.findall(r"\b\w+\b", source))


@pytest.mark.parametrize("path", sorted((ROOT / "examples").rglob("*.py")), ids=lambda p: p.name)
def test_example_keywords(path: Path) -> None:
    """Check public calls without running optional timing diagnostics."""
    source = path.read_text(encoding="utf-8-sig")
    _check_keywords(ast.parse(source, filename=str(path)), str(path))
