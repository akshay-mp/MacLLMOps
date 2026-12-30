import json
import unittest
from task import evaluate_expression


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"expression":"2 + 3 * (4 - 1)"}')
        expected = json.loads('11')
        self.assertEqual(evaluate_expression(payload), expected)


if __name__ == "__main__":
    unittest.main()
