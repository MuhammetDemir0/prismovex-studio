import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from catalog import OPERATIONS, Operation, Parameter, validate_catalog


class CatalogTests(unittest.TestCase):
    def test_shipped_catalog_is_valid(self):
        validate_catalog()
        self.assertGreater(len(OPERATIONS), 25)

    def test_duplicate_keys_and_invalid_defaults_fail_early(self):
        item = Operation("gray", "Gray", "Basics", "")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_catalog((item, item))
        bad = Operation("bad", "Bad", "Basics", "", (Parameter("amount", "Amount", "int", 9, 0, 5),))
        with self.assertRaisesRegex(ValueError, "Invalid range"):
            validate_catalog((bad,))


if __name__ == "__main__":
    unittest.main()
