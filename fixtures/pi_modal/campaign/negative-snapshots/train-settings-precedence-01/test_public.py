import json
import unittest
from task import resolve_settings


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"cli":{" region ":"north"},"defaults":{"limit":10,"region":"west"},"environment":{"REGION":"east","debug":true}}')
        expected = json.loads('{"debug":true,"limit":10,"region":"north"}')
        self.assertEqual(resolve_settings(payload), expected)


if __name__ == "__main__":
    unittest.main()
