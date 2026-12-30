import json
import unittest
from task import merge_pages


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"pages":[{"items":[{"id":"a-2","v":1},{"id":"b-2","v":2}]},{"items":[{"id":"a-2","v":9},{"id":"c-2","v":3}]}]}')
        expected = json.loads('[{"id":"a-2","v":1},{"id":"b-2","v":2},{"id":"c-2","v":3}]')
        self.assertEqual(merge_pages(payload), expected)


if __name__ == "__main__":
    unittest.main()
