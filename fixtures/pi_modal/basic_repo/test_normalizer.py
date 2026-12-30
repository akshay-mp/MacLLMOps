import unittest

from normalizer import normalize_email


class NormalizeEmailTests(unittest.TestCase):
    def test_trims_and_lowercases(self):
        self.assertEqual(normalize_email("  Ada@Example.COM  "), "ada@example.com")
