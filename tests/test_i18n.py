"""Every user-visible English string must have a Turkish translation."""

import ast
import re
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from analysis import SOURCES, TONES  # noqa: E402
from catalog import GROUPS, OPERATIONS  # noqa: E402
from i18n import NAMES, TR  # noqa: E402
from presets import SOLUTIONS  # noqa: E402
from shell import SHORTCUTS, MainWindow  # noqa: E402
from widgets.viewer import VIEW_MODES  # noqa: E402
from workspaces import scan  # noqa: E402
from workspaces.base import Workspace  # noqa: E402

# Literal patterns that reach the user: t("…") and t('…') (inside f-strings),
# translate("…"), status templates, raised ValueErrors, operation info messages
# and labels passed through t(label).
PATTERNS = (
    r'\bt\("([^"]+)"\)',
    r"\bt\('([^']+)'\)",
    r'translate\("([^"]+)"',
    r'set_status\(\s*"([^"]+)"',
    r'notify\(\s*"([^"]+)"',
    r'warn\(\s*"([^"]+)",\s*"([^"]+)"\)',
    r'raise ValueError\("([^"]+)"\)',
    r'"message": "([^"]+)"',
    r'set_series\([^"\n]*"([^"]+)"',
    r'title = "([A-Z][^"]+)"',
    r'return "([^"]+)", "([^"]+)"',
)
# Labels that are kept in tuples and translated through a variable.
INDIRECT = {
    "Open image", "Batch…", "Close image", "Save result", "Fit both", "Reset", "Compare", "Split",
    "Original only", "Result only", "Same as input", "Gray", "Color", "BGRA", "Luminance", "RGB channels",
    "RGB CHANNELS · ORIGINAL", "RGB CHANNELS · RESULT", "LUMINANCE · ORIGINAL vs RESULT",
    "Histogram", "Measure", "Inspect", "Quality", "top-left", "top-right", "bottom-right", "bottom-left",
    "Tolerance", "Min defect area (px)", "Allowed defects", "Max defect area (px)", "Before / after", "Updating…",
} | set(SOURCES) | set(TONES) | {text for item in SOLUTIONS for text in (item.title, item.sector, item.description)} \
  | {text for _keys, text in SHORTCUTS} | {label for _mode, label in VIEW_MODES} | set(scan.OUTPUTS) \
  | {label for label, _value in scan.CLEANUPS}


def workspace_strings() -> set[str]:
    """Titles, tips and view headings declared on the workspace classes."""
    strings = set()
    for cls in Workspace.__subclasses__():
        strings |= {cls.title, cls.tip, *cls.headings, *getattr(cls, "game_headings", ())}
    return strings


def catalogue_strings() -> set[str]:
    strings = set(GROUPS)
    for op in OPERATIONS:
        strings |= {op.label, op.explanation}
        for parameter in op.parameters:
            strings.add(parameter.label)
            strings |= set(parameter.choices)
    return strings


def source_strings() -> set[str]:
    strings = set()
    for path in SRC.rglob("*.py"):
        if path.name in ("i18n.py", "make_readme.py", "make_samples.py", "make_icon.py", "capture_ui.py"):
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in PATTERNS:
            for match in re.finditer(pattern, text):
                strings |= {group for group in match.groups() if group}
    return strings


def call_strings() -> set[str]:
    """First string argument of t(), translate(), notify() and warn() calls, found with the parser.

    Python joins adjacent literals ("part one " "part two") into one constant, so
    long texts split over several lines are checked too (the regex patterns miss them).
    """
    strings = set()
    for path in SRC.rglob("*.py"):
        if path.name in ("i18n.py", "make_readme.py", "make_samples.py", "make_icon.py", "capture_ui.py"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name in ("t", "translate", "notify", "warn", "ask_image_path"):
                for argument in node.args[:2 if name == "warn" else 1]:
                    if isinstance(argument, ast.Constant) and isinstance(argument.value, str) and argument.value.strip():
                        strings.add(argument.value)
    return strings


class TranslationTests(unittest.TestCase):
    def assert_translated(self, strings):
        missing = sorted(text for text in strings if text not in TR and text not in NAMES)
        self.assertEqual(missing, [], "Missing Turkish translations")

    def test_catalogue_is_translated(self):
        self.assert_translated(catalogue_strings())

    def test_interface_and_error_strings_are_translated(self):
        found = source_strings() | call_strings()
        self.assertGreater(len(found), 80, "string scan found too little; patterns are stale")
        self.assert_translated(found | INDIRECT | workspace_strings())
        self.assertGreaterEqual(len(Workspace.__subclasses__()), 6)
        self.assertTrue(MainWindow)

    def test_placeholders_survive_translation(self):
        for english, turkish in TR.items():
            self.assertEqual(sorted(re.findall(r"\{\w+\}", english)), sorted(re.findall(r"\{\w+\}", turkish)), english)


if __name__ == "__main__":
    unittest.main()
