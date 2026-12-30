import json
import unittest
from task import account_totals

class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"entries":[{"account":"Z-2","cents":0},{"account":" ","cents":90},{"account":"A-2","cents":"7"},null]}')
        self.assertEqual(account_totals(payload), json.loads('{"Z-2":0}'))

if __name__ == "__main__":
    unittest.main()
