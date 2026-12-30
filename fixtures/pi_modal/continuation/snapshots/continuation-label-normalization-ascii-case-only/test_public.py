import json
import unittest
from task import normalize_labels

class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"labels":[" Straße ","STRASSE","  ","Review-2"]}')
        self.assertEqual(normalize_labels(payload), json.loads('["strasse","review-2"]'))

if __name__ == "__main__":
    unittest.main()
