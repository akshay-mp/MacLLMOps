import json
import unittest
from task import resolve_settings

class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"cli":{"theme":"contrast"},"defaults":{"theme":"light"},"environment":{"  ":"ignored","THEME":"dark"}}')
        self.assertEqual(resolve_settings(payload), json.loads('{"theme":"contrast"}'))

if __name__ == "__main__":
    unittest.main()
