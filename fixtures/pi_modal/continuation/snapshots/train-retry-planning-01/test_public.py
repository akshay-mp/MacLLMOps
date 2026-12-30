import json
import unittest
from task import retry_delays


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"attempts":5,"base_seconds":1.2,"factor":2,"max_seconds":5}')
        expected = json.loads('[1.2,2.4,4.8,5,5]')
        self.assertEqual(retry_delays(payload), expected)


if __name__ == "__main__":
    unittest.main()
