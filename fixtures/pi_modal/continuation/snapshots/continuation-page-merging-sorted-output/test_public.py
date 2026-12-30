import json
import unittest
from task import merge_pages

class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"pages":[{"items":[{"id":"x","v":1},{"id":"x","v":2},{"id":"y","v":3}]},{"items":[null,{"id":"","v":4},{"id":"z","v":5}]}]}')
        self.assertEqual(merge_pages(payload), json.loads('[{"id":"x","v":1},{"id":"y","v":3},{"id":"z","v":5}]'))

if __name__ == "__main__":
    unittest.main()
