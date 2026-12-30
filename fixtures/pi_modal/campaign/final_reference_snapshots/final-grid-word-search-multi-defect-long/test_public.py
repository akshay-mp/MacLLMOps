import json
import unittest
from task import find_grid_words


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads('{"grid":["CATS","RTAE","DOGS"],"words":["CAT","STAR","DOG","CRD","CAC","MISSING"]}')
        expected = json.loads('[{"path":[[0,0],[0,1],[0,2]],"word":"CAT"},{"path":[[0,3],[0,2],[0,1],[1,0]],"word":"STAR"},{"path":[[2,0],[2,1],[2,2]],"word":"DOG"},{"path":[[0,0],[1,0],[2,0]],"word":"CRD"},{"path":null,"word":"CAC"},{"path":null,"word":"MISSING"}]')
        self.assertEqual(find_grid_words(payload), expected)


if __name__ == "__main__":
    unittest.main()
