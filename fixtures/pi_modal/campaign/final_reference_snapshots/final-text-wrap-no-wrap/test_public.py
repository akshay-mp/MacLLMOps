import json
import unittest
from task import wrap_text


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"text":"Small\\nwords fit on a line","width":12}')
        expected = json.loads('["Small","words fit on","a line"]')
        self.assertEqual(wrap_text(payload), expected)


if __name__ == "__main__":
    unittest.main()
