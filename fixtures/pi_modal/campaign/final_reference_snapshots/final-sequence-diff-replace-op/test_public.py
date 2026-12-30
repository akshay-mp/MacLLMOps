import json
import unittest
from task import sequence_diff


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"after":["red","gold","blue"],"before":["red","green","blue"]}')
        expected = json.loads('[{"op":"equal","value":"red"},{"op":"delete","value":"green"},{"op":"insert","value":"gold"},{"op":"equal","value":"blue"}]')
        self.assertEqual(sequence_diff(payload), expected)


if __name__ == "__main__":
    unittest.main()
