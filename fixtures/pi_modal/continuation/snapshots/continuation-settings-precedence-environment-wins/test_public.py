import json
import unittest
from task import resolve_settings

class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"cli":{" region ":"north"},"defaults":{"limit":10,"region":"west"},"environment":{"REGION":"east","debug":true}}')
        self.assertEqual(resolve_settings(payload), json.loads('{"debug":true,"limit":10,"region":"north"}'))

if __name__ == "__main__":
    unittest.main()
