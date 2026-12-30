import json
import unittest
from task import dependency_order

class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"dependencies":{"a":["b"],"b":["a"]}}')
        with self.assertRaises(ValueError):
            dependency_order(payload)

if __name__ == "__main__":
    unittest.main()
