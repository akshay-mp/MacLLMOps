import json
import unittest
from task import select_csv_rows


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"columns":["name","note"],"text":"name,team,note\\nAda,blue,ready\\nLin,red,hold\\n","where":{"column":"team","equals":"blue"}}')
        expected = json.loads('[{"name":"Ada","note":"ready"}]')
        self.assertEqual(select_csv_rows(payload), expected)


if __name__ == "__main__":
    unittest.main()
