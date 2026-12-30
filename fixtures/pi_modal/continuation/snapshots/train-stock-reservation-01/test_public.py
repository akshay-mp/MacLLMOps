import json
import unittest
from task import reserve_stock


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"requests":[{"id":"one","quantity":3,"sku":"S"},{"id":"two","quantity":4,"sku":"S"},{"id":"three","quantity":1,"sku":"T"}],"stock":{"S":6,"T":1}}')
        expected = json.loads('{"accepted":["one","three"],"rejected":["two"],"stock":{"S":3,"T":0}}')
        self.assertEqual(reserve_stock(payload), expected)


if __name__ == "__main__":
    unittest.main()
