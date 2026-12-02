"""权重域校验与样例越界用例测试。"""
import json
import unittest
from pathlib import Path

from pathengine.model import MAX_WEIGHT, WeightValidationError, validate_weight
from pathengine.benchmark import load_sample
from pathengine.engine import PathEngine
from pathengine.model import Edge

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "sample_graph.json"


class TestWeightValidation(unittest.TestCase):
    def test_boundary_values_accepted(self):
        self.assertEqual(validate_weight(0), 0)
        self.assertEqual(validate_weight(MAX_WEIGHT), MAX_WEIGHT)
        self.assertEqual(validate_weight(7), 7)

    def test_invalid_cases(self):
        cases = [
            (-1, "negative"),
            (-10**9, "negative"),
            (MAX_WEIGHT + 1, "out_of_range"),
            (9_999_999_999, "out_of_range"),
            (1.5, "non_integer"),
            (0.25, "non_integer"),
            (float("nan"), "nan_inf"),
            (float("inf"), "nan_inf"),
            (float("-inf"), "nan_inf"),
            ("heavy", "type"),
            (None, "type"),
            (True, "bool"),
            (False, "bool"),
        ]
        for value, code in cases:
            with self.subTest(value=value):
                with self.assertRaises(WeightValidationError) as ctx:
                    validate_weight(value)
                self.assertEqual(ctx.exception.code, code)

    def test_float_integral_but_huge_is_out_of_range(self):
        # 1e40 是整数值浮点，但远超上界。
        with self.assertRaises(WeightValidationError) as ctx:
            validate_weight(1e40)
        self.assertEqual(ctx.exception.code, "out_of_range")

    def test_sample_out_of_bounds_cases_all_rejected(self):
        spec = load_sample(SAMPLE)
        self.assertTrue(spec["out_of_bounds_cases"])
        for case in spec["out_of_bounds_cases"]:
            with self.subTest(label=case["label"]):
                with self.assertRaises(WeightValidationError) as ctx:
                    validate_weight(case["weight"], spec["weight_max"])
                self.assertEqual(ctx.exception.code, case["expected_code"])

    def test_engine_rejects_bad_update_without_new_version(self):
        spec = load_sample(SAMPLE)
        nodes = tuple(spec["nodes"])
        edges = [Edge(e["eid"], e["u"], e["v"], e["weight"], True) for e in spec["edges"]]
        engine = PathEngine(nodes, edges)
        before = engine.current_version()
        with self.assertRaises(WeightValidationError):
            engine.update_edge("e01", weight=9_999_999_999)
        with self.assertRaises(WeightValidationError):
            engine.update_edge("e02", weight=-3)
        self.assertEqual(engine.current_version(), before)
        # 未知边同样报错且不产生版本。
        with self.assertRaises(Exception):
            engine.update_edge("no-such-edge", weight=1)
        self.assertEqual(engine.current_version(), before)
        engine.close()


if __name__ == "__main__":
    unittest.main()
