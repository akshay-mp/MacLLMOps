import json
import unittest
from task import normalize_labels


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"labels":[" Queue 2 ","queue 2","","DONE-2 "]}')
        expected = json.loads('["queue 2","done-2"]')
        self.assertEqual(normalize_labels(payload), expected)


if __name__ == "__main__":
    unittest.main()
