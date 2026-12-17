import unittest
from unittest.mock import patch
import app
from evaluate import evaluate


class Retrieval(unittest.TestCase):
    def test_eval(self):
        self.assertEqual(evaluate(), (8, 8))

    def test_hidden(self):
        self.assertFalse(app.run(dict(question="Vendor renewal approvals", role="manager"))["rows"])

    @patch.dict("os.environ", {"ATLAS_MANAGER_KEY":"test", "ATLAS_MODEL":""})
    def test_access(self):
        with self.assertRaises(ValueError):
            app.run(dict(question="vendor", token="bad"))
        self.assertIn("OPS-06", app.run(dict(question="vendor", token="test"))["summary"])

    @patch.dict("os.environ", {"ATLAS_MODEL":"mock"})
    @patch("app.generate", side_effect=OSError)
    def test_fallback(self, mock):
        self.assertEqual(app.run(dict(question="annual leave"))["stats"]["Mode"], "Fallback")

    def test_empty(self):
        with self.assertRaises(ValueError):
            app.run(dict(question="   "))
