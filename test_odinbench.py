import unittest

import odinbench


class OdinBenchTests(unittest.TestCase):
    def test_parse_plain_json(self):
        self.assertEqual(odinbench.parse_json_object('{"all_pass": true}'), {"all_pass": True})

    def test_parse_fenced_json(self):
        text = '```json\n{"all_pass": true}\n```'
        self.assertEqual(odinbench.parse_json_object(text), {"all_pass": True})

    def test_summarize(self):
        rows = [
            {"model": "ollama:test", "passed": True, "latency_s": 1.0},
            {"model": "ollama:test", "passed": False, "latency_s": 3.0},
        ]
        self.assertEqual(
            odinbench.summarize(rows)["ollama:test"],
            {"passed": 1, "total": 2, "pass_rate": 50.0, "avg_latency_s": 2.0},
        )


if __name__ == "__main__":
    unittest.main()
