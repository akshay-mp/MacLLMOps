import json
import unittest
from task import roman_numerals


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"decode":["IV","IX","LVIII","MCMXCIV"],"encode":[4,9,58,1994]}')
        expected = json.loads('{"decoded":[4,9,58,1994],"encoded":["IV","IX","LVIII","MCMXCIV"]}')
        self.assertEqual(roman_numerals(payload), expected)


if __name__ == "__main__":
    unittest.main()
