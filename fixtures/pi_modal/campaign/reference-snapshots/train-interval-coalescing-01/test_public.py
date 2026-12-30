import json
import unittest
from task import merge_intervals


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"intervals":[{"end":13,"start":10},{"end":3,"start":1},{"end":5,"start":3},{"end":20,"start":20}]}')
        expected = json.loads('[[1,5],[10,13],[20,20]]')
        self.assertEqual(merge_intervals(payload), expected)


if __name__ == "__main__":
    unittest.main()
