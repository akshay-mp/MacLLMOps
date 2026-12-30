import json
import unittest
from task import merge_intervals

class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"intervals":[{"end":9,"start":4},{"end":4,"start":2},{"end":12,"start":15},null,{"end":13,"start":12}]}')
        self.assertEqual(merge_intervals(payload), json.loads('[[2,9],[12,13]]'))

if __name__ == "__main__":
    unittest.main()
