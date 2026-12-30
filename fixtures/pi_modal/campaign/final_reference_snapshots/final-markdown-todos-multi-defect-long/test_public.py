import json
import unittest
from task import parse_markdown_todos


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"lines":["# Plan","- [ ] Draft","  * [x] Review","+ [X] Ship","- [x] "]}')
        expected = json.loads('[{"done":false,"indent":0,"line":2,"text":"Draft"},{"done":true,"indent":2,"line":3,"text":"Review"},{"done":true,"indent":0,"line":4,"text":"Ship"},{"done":true,"indent":0,"line":5,"text":""}]')
        self.assertEqual(parse_markdown_todos(payload), expected)


if __name__ == "__main__":
    unittest.main()
