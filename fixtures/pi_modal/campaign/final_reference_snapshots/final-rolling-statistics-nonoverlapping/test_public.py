import json
import unittest
from task import rolling_statistics


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"values":[4,1,9,2],"window":3}')
        expected = json.loads('[{"max":9,"median":4,"min":1,"start":0},{"max":9,"median":2,"min":1,"start":1}]')
        self.assertEqual(rolling_statistics(payload), expected)


if __name__ == "__main__":
    unittest.main()
