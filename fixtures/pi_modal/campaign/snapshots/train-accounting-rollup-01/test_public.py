import json
import unittest
from task import account_totals


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"entries":[{"account":" A-2 ","cents":125},{"account":"B-2","cents":-40},{"account":"A-2","cents":15}]}')
        expected = json.loads('{"A-2":140,"B-2":-40}')
        self.assertEqual(account_totals(payload), expected)


if __name__ == "__main__":
    unittest.main()
