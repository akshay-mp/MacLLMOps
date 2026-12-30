import json
import unittest
from task import retry_delays

class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"attempts":0,"base_seconds":3,"factor":2,"max_seconds":10}')
        self.assertEqual(retry_delays(payload), json.loads('[]'))

if __name__ == "__main__":
    unittest.main()
