import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from document import ImageDocument, RecipeStep, recipe_from_json, recipe_to_json, run_recipe
from engine import apply_operation


class DocumentTests(unittest.TestCase):
    def test_history_owns_original_and_drops_redo_branch(self):
        source = np.array([[10, 20]], np.uint8)
        document = ImageDocument()
        document.open(source, "photo.png")
        source[0, 0] = 99
        self.assertEqual(int(document.original[0, 0]), 10)
        self.assertFalse(document.original.flags.writeable)
        document.commit("negative", {}, np.array([[30, 40]], np.uint8))
        document.commit("gamma", {"gamma": 0.5}, np.array([[50, 60]], np.uint8))
        self.assertTrue(document.undo())
        document.commit("flip_h", {}, np.array([[70, 80]], np.uint8))
        self.assertEqual([step.key for step in document.history], [None, "negative", "flip_h"])
        self.assertFalse(document.redo())
        document.reset()
        self.assertEqual(len(document.history), 1)
        self.assertEqual(document.path.name, "photo.png")
        document.close()
        self.assertIsNone(document.current)
        self.assertIsNone(document.path)

    def test_memory_budget_keeps_original_latest_and_full_recipe(self):
        document = ImageDocument(max_states=3, max_bytes=10)
        document.open(np.zeros((2, 2), np.uint8))
        for number in range(5):
            document.commit("gamma", {"gamma": 1.0 + number / 10}, np.full((2, 2), number, np.uint8))
        self.assertEqual(len(document.history), 2)
        self.assertEqual(document.cursor, 1)
        self.assertEqual([step.params["gamma"] for step in document.recipe()], [1.0, 1.1, 1.2, 1.3, 1.4])

    def test_modified_flag_follows_saves_and_navigation(self):
        document = ImageDocument()
        document.open(np.zeros((2, 2), np.uint8))
        self.assertFalse(document.is_modified)
        document.commit("negative", {}, np.full((2, 2), 255, np.uint8))
        self.assertTrue(document.is_modified)
        document.mark_saved()
        self.assertFalse(document.is_modified)
        document.undo()
        self.assertFalse(document.is_modified)          # the original is never "unsaved"
        document.redo()
        self.assertFalse(document.is_modified)

    def test_recipe_roundtrip_and_replay(self):
        image = np.arange(64, dtype=np.uint8).reshape(8, 8)
        steps = [RecipeStep("negative", {}), RecipeStep("gamma", {"gamma": 0.5})]
        parsed = recipe_from_json(recipe_to_json(steps))
        self.assertEqual([step.key for step in parsed], ["negative", "gamma"])
        self.assertEqual(parsed[1].params, {"gamma": 0.5})
        outputs = run_recipe(image, parsed)
        expected = apply_operation(apply_operation(image, "negative"), "gamma", {"gamma": 0.5})
        self.assertTrue(np.array_equal(outputs[-1][1], expected))
        with self.assertRaises(InterruptedError):
            run_recipe(image, parsed, progress=lambda index: index < 1)

    def test_recipe_rejects_invalid_files(self):
        for text in ("{", "[]", '{"format": "other"}', '{"format": "prismovex.recipe", "version": 99, "steps": []}',
                     '{"format": "prismovex.recipe", "version": 1, "steps": []}',
                     '{"format": "prismovex.recipe", "version": 1, "steps": [{"operation": "rm -rf"}]}',
                     '{"format": "prismovex.recipe", "version": 1, "steps": [{"operation": "gamma", "parameters": {"gamma": 99}}]}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                recipe_from_json(text)


if __name__ == "__main__":
    unittest.main()
