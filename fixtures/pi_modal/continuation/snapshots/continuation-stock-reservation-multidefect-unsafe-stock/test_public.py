import json
import unittest
from task import reserve_stock

class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"requests":[{"id":"bad","quantity":0,"sku":"S"},{"id":"large","quantity":3,"sku":"S"},{"id":"ok","quantity":1,"sku":"X"}],"stock":{"S":2}}')
        self.assertEqual(reserve_stock(payload), json.loads('{"accepted":[],"rejected":["bad","large","ok"],"stock":{"S":2}}'))

if __name__ == "__main__":
    unittest.main()
