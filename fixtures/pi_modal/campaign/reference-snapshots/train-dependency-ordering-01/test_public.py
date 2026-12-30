import json
import unittest
from task import dependency_order


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"dependencies":{"build":["lint"],"lint":[],"publish":["test"],"test":["build"]}}')
        expected = json.loads('["lint","build","test","publish"]')
        self.assertEqual(dependency_order(payload), expected)


if __name__ == "__main__":
    unittest.main()
