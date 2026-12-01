# -*- coding: utf-8 -*-
"""
验收测试：精确分数断言，手算期望值。
运行：python -I -B test_ccf_chain.py
覆盖：共享检查复用、共因未固定的误判、独立来源对照、互斥因子权重、
      解释分并列按因子号、权重缺项/和不为 1 的拒绝与残差、逐状态参考表、CLI。
"""
import json
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # python -I 不自动加入脚本目录

from ccf_chain import (
    InputError,
    STATE_TABLE_LIMIT,
    build_report,
    chain_failure_prob,
    disable_audit,
    factor_analysis,
    naive_independent_baseline,
    parse_input,
    state_reference_table,
    tree_walk_shared_leaf_miscount,
)

EX = ROOT / "examples"


def load(name: str) -> dict:
    with open(EX / name, "r", encoding="utf-8") as fh:
        return parse_input(json.load(fh))


def F(text: str) -> Fraction:
    return Fraction(text)


class TestASharedCheck(unittest.TestCase):
    """A：同一检查 b1 被 g1、g2 两处引用，必须复用同一次抽样。"""

    @classmethod
    def setUpClass(cls):
        cls.model = load("A_shared_check.json")

    def test_full_probability(self):
        # g2 = (b1∨b2) ∧ b1 = b1（吸收律，b2 对 g2 冗余）
        # root = b1 ∧ b3 = 1/2 × 1/3 = 1/6
        self.assertEqual(chain_failure_prob(self.model), F("1/6"))

    def test_tree_walk_miscount_detects_independent_treatment(self):
        # 错误的树展开：AND(OR(b1,b2), b1) 把 b1 抽两次
        #   = [1-(1/2)(1/2)] × 1/2 = 3/8，再 × 1/3 = 1/8 ≠ 1/6
        self.assertEqual(tree_walk_shared_leaf_miscount(self.model), F("1/8"))

    def test_disable_deltas(self):
        rows = {r["check"]: r for r in disable_audit(self.model)}
        # 停用 b1（固定失效）：g2 恒失效，root = b3 -> 1/3，Δ = 1/3 - 1/6 = 1/6
        self.assertEqual(rows["b1"]["delta"], F("1/6"))
        self.assertEqual(rows["b1"]["reference_count"], 2)
        self.assertEqual(set(rows["b1"]["referenced_by"]), {"g1", "g2"})
        # 停用 b2：root 仍 = b1∧b3（b2 对 g2 是冗余输入），Δ = 0
        self.assertEqual(rows["b2"]["delta"], F("0"))
        # 停用 b3（固定失效）：root 退化为 g2=b1，概率 1/2，Δ = 1/2 - 1/6 = 1/3
        self.assertEqual(rows["b3"]["delta"], F("1/3"))

    def test_state_table_covers_probability_mass(self):
        table = state_reference_table(self.model)
        self.assertEqual(len(table), 2 ** 3)
        self.assertEqual(sum((r["probability"] for r in table), Fraction(0)),
                         Fraction(1))

    def test_state_table_bits_align_with_check_order(self):
        # 位串第 j 位必须对应 checks[j]：仅 b1 失效 -> 100；仅 b3 失效 -> 001
        model = self.model
        by_bits = {row["bits"]: row for row in state_reference_table(model)}
        self.assertEqual(by_bits[(1, 0, 0)]["failed_checks"], ["b1"])
        self.assertEqual(by_bits[(0, 0, 1)]["failed_checks"], ["b3"])
        self.assertTrue(by_bits[(1, 0, 1)]["root_failed"])   # b1、b3 失效
        self.assertFalse(by_bits[(0, 1, 0)]["root_failed"])  # 仅 b2 失效


class TestBCommonCauseMisjudgment(unittest.TestCase):
    """B：共因未固定时，独立基线高估 OR 链失效。"""

    @classmethod
    def setUpClass(cls):
        cls.model = load("B_common_cause.json")

    def test_full_probability(self):
        # f1=0：两者都正常；f1=1：两者都失效 -> P(root 失效)=1/2
        self.assertEqual(chain_failure_prob(self.model), F("1/2"))

    def test_naive_baseline_overestimates(self):
        # 边缘各 1/2，独立假设下 OR 失效 = 1 - 1/4 = 3/4（误判）
        self.assertEqual(naive_independent_baseline(self.model), F("3/4"))

    def test_best_single_cause_explains_entire_gap(self):
        rows = factor_analysis(self.model)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r["factor"], "f1")
        self.assertEqual(r["conditional_chain_failure"][0], F("0"))
        self.assertEqual(r["conditional_chain_failure"][1], F("1"))
        self.assertEqual(r["single_factor_model_prob"], F("1/2"))
        self.assertEqual(r["explain_score"], F("1/4"))
        report = build_report(self.model)
        self.assertEqual(report["best_single_common_cause"]["factor"], "f1")
        self.assertEqual(F(report["best_single_common_cause"]["residual_gap"]),
                         F("0"))

    def test_disable_one_check_is_irrelevant_to_structure_but_pins_failure(self):
        # b1、b2 完全相关；把 b1 固定为失效后 OR 恒失效：1/2 -> 1，Δ = 1/2
        for r in disable_audit(self.model):
            self.assertEqual(r["delta"], F("1/2"))


class TestB2IndependentSources(unittest.TestCase):
    """B2：不同 id + 相同边缘概率 = 独立来源，与 B 形成可区分对照。"""

    @classmethod
    def setUpClass(cls):
        cls.model = load("B2_independent_sources.json")

    def test_independent_sources_match_naive_baseline(self):
        # 无共因且检查独立，全模型 = 基线 = 3/4，风险差距为 0
        self.assertEqual(chain_failure_prob(self.model), F("3/4"))
        self.assertEqual(naive_independent_baseline(self.model), F("3/4"))
        report = build_report(self.model)
        self.assertEqual(F(report["risk_gap"]["absolute"]["fraction"]), F("0"))
        self.assertIsNone(report["best_single_common_cause"])

    def test_distinguishable_from_shared_correlated_case(self):
        model_b = load("B_common_cause.json")
        self.assertNotEqual(chain_failure_prob(self.model),
                            chain_failure_prob(model_b))

    def test_disable_delta_is_nonzero_for_independent_check(self):
        # 停用 b1（固定失效）：OR 恒失效 = 1，Δ = 1 - 3/4 = 1/4
        rows = {r["check"]: r for r in disable_audit(self.model)}
        self.assertEqual(rows["b1"]["delta"], F("1/4"))


class TestCMutexFactors(unittest.TestCase):
    """C：互斥因子，11 组合权重为 0 但必须显式给出；零权重组合不产生概率质量。"""

    @classmethod
    def setUpClass(cls):
        cls.model = load("C_mutex_factors.json")

    def test_full_probability(self):
        # 00 正常；01 时 b2 失效；10 时 b1 失效；11 权重 0 -> 2/3
        self.assertEqual(chain_failure_prob(self.model), F("2/3"))

    def test_naive_baseline(self):
        # 边缘 m1=m2=1/3，独立 OR = 1 - (2/3)^2 = 5/9
        self.assertEqual(naive_independent_baseline(self.model), F("5/9"))

    def test_conditional_tables(self):
        rows = {r["factor"]: r for r in factor_analysis(self.model)}
        # P(失效|f1=0)=P(01)/P(00∪01)=(1/3)/(2/3)=1/2；P(失效|f1=1)=1
        self.assertEqual(rows["f1"]["conditional_chain_failure"][0], F("1/2"))
        self.assertEqual(rows["f1"]["conditional_chain_failure"][1], F("1"))
        # f2 对称
        self.assertEqual(rows["f2"]["conditional_chain_failure"][0], F("1/2"))
        self.assertEqual(rows["f2"]["conditional_chain_failure"][1], F("1"))


class TestDTieBreak(unittest.TestCase):
    """D：f1、f2 完全相关（00/11 各半），两者解释分相同，并列时按因子号取 f1。"""

    @classmethod
    def setUpClass(cls):
        cls.model = load("D_tie_break.json")

    def test_full_probability_and_gap(self):
        # AND 仅在 11（权重 1/2）失效 -> 1/2
        self.assertEqual(chain_failure_prob(self.model), F("1/2"))
        # 边缘 m1=m2=1/2，独立 AND = 1/4，全模型高估风险差距 1/4
        self.assertEqual(naive_independent_baseline(self.model), F("1/4"))

    def test_tie_broken_by_factor_index(self):
        rows = factor_analysis(self.model)
        # 任一单因子都完全确定整链：单因子模型 = 1/2，解释分 = 1/4
        self.assertEqual(rows[0]["explain_score"], F("1/4"))
        self.assertEqual(rows[1]["explain_score"], F("1/4"))
        report = build_report(self.model)
        self.assertEqual(report["best_single_common_cause"]["factor"], "f1")
        self.assertEqual(F(report["best_single_common_cause"]["residual_gap"]),
                         F("0"))


class TestWeightValidation(unittest.TestCase):
    """联合权重缺项/多余项/和不为 1：拒绝并说明残差。"""

    def _base(self):
        with open(EX / "B_common_cause.json", "r", encoding="utf-8") as fh:
            return json.load(fh)

    def test_missing_combo_reports_residual(self):
        data = self._base()
        del data["joint_weights"]["1"]  # 缺项
        with self.assertRaises(InputError) as ctx:
            parse_input(data)
        self.assertIn("缺项", str(ctx.exception))
        self.assertIn("残差", str(ctx.exception))

    def test_wrong_sum_reports_signed_residual(self):
        data = self._base()
        data["joint_weights"] = {"0": "1/3", "1": "1/3"}  # 和 2/3，残差 1/3
        with self.assertRaises(InputError) as ctx:
            parse_input(data)
        self.assertIn("总和", str(ctx.exception))
        self.assertIn("1/3", str(ctx.exception))

    def test_duplicate_combo_rejected(self):
        data = self._base()
        data["joint_weights"] = [
            {"combo": "0", "weight": "1/2"},
            {"combo": "0", "weight": "1/2"},
        ]
        with self.assertRaises(InputError) as ctx:
            parse_input(data)
        self.assertIn("重复", str(ctx.exception))

    def test_out_of_range_weight_rejected(self):
        data = self._base()
        data["joint_weights"] = {"0": "3/2", "1": "-1/2"}
        with self.assertRaises(InputError):
            parse_input(data)

    def test_extra_combo_rejected(self):
        # k=2 时构造形状合法但超出组合集合的多余项
        data = {
            "factors": [{"id": "f1"}, {"id": "f2"}],
            "joint_weights": {
                "00": "1/4", "01": "1/4", "10": "1/4", "11": "1/8",
                "0": "1/8",  # 形状非法
            },
            "checks": [{"id": "b1",
                        "p_fail": {"00": "0", "01": "0", "10": "1", "11": "1"}}],
            "nodes": [{"id": "root", "op": "OR", "inputs": ["b1"]}],
            "root": "root",
        }
        with self.assertRaises(InputError) as ctx:
            parse_input(data)
        self.assertIn("非法", str(ctx.exception))

        # 全合法形状下的多余项：重复键以列表形式触发集合检查
        data["joint_weights"] = [
            {"combo": "00", "weight": "1/4"},
            {"combo": "01", "weight": "1/4"},
            {"combo": "10", "weight": "1/4"},
            {"combo": "11", "weight": "1/4"},
            {"combo": "00", "weight": "0"},
        ]
        with self.assertRaises(InputError) as ctx:
            parse_input(data)
        self.assertIn("重复", str(ctx.exception))

    def test_illegal_key_shape_rejected(self):
        data = self._base()
        data["joint_weights"] = {"0": "1/2", "1": "1/4", "2": "1/4"}
        with self.assertRaises(InputError) as ctx:
            parse_input(data)
        self.assertIn("非法", str(ctx.exception))

    def test_mutex_zero_weight_must_be_explicit(self):
        with open(EX / "C_mutex_factors.json", "r", encoding="utf-") as fh:
            data = json.load(fh)
        del data["joint_weights"]["11"]  # 互斥组合权重为 0 也必须显式列出
        with self.assertRaises(InputError) as ctx:
            parse_input(data)
        self.assertIn("缺项", str(ctx.exception))

    def test_float_input_rejected(self):
        data = self._base()
        data["joint_weights"] = {"0": 0.5, "1": 0.5}
        with self.assertRaises(InputError) as ctx:
            parse_input(data)
        self.assertIn("浮点", str(ctx.exception))


class TestStructuralAndLimitValidation(unittest.TestCase):
    def test_cycle_rejected(self):
        data = {
            "factors": [],
            "checks": [{"id": "b1", "p_fail": "1/2"}],
            "nodes": [
                {"id": "g1", "op": "AND", "inputs": ["g2"]},
                {"id": "g2", "op": "AND", "inputs": ["g1", "b1"]},
                {"id": "root", "op": "AND", "inputs": ["g1"]},
            ],
            "root": "root",
        }
        with self.assertRaises(InputError) as ctx:
            parse_input(data)
        self.assertIn("环", str(ctx.exception))

    def test_limits_enforced(self):
        checks = [{"id": f"b{i}", "p_fail": "1/2"} for i in range(9)]
        data = {"factors": [], "checks": checks,
                "nodes": [{"id": "root", "op": "OR",
                           "inputs": [c["id"] for c in checks]}],
                "root": "root"}
        with self.assertRaises(InputError) as ctx:
            parse_input(data)
        self.assertIn("8", str(ctx.exception))

    def test_unknown_reference_rejected(self):
        data = {
            "factors": [],
            "checks": [{"id": "b1", "p_fail": "1/2"}],
            "nodes": [{"id": "root", "op": "OR", "inputs": ["b1", "ghost"]}],
            "root": "root",
        }
        with self.assertRaises(InputError) as ctx:
            parse_input(data)
        self.assertIn("ghost", str(ctx.exception))


class TestStateTableAndScale(unittest.TestCase):
    def test_five_checks_skip_state_table(self):
        checks = [{"id": f"b{i}", "p_fail": f"1/{i+2}"} for i in range(5)]
        data = {
            "factors": [],
            "checks": checks,
            "nodes": [{"id": "root", "op": "AND",
                       "inputs": [c["id"] for c in checks]}],
            "root": "root",
        }
        model = parse_input(data)
        report = build_report(model)
        self.assertIsNone(report["state_reference_table"])
        # 精确概率仍可枚举：∏ 1/(i+2), i=0..4 = 1/(2·3·4·5·6) = 1/720
        self.assertEqual(F(report["chain_failure_prob"]["fraction"]),
                         F("1/720"))

    def test_eight_checks_enumeration_exact(self):
        # 8 检查全 AND，每个 1/2 -> 1/256，验证最大规模精确枚举
        checks = [{"id": f"b{i}", "p_fail": "1/2"} for i in range(8)]
        data = {
            "factors": [],
            "checks": checks,
            "nodes": [{"id": "root", "op": "AND",
                       "inputs": [c["id"] for c in checks]}],
            "root": "root",
        }
        model = parse_input(data)
        self.assertEqual(chain_failure_prob(model), F("1/256"))

    def test_table_limit_constant(self):
        self.assertEqual(STATE_TABLE_LIMIT, 4)

    def test_max_size_smoke_3_factors_8_checks_12_nodes(self):
        # 满规模：3 因子均匀联合权重，8 检查，12 复合节点（含共享引用与多层 AND/OR）
        combos = ["".join(str((m >> (2 - j)) & 1) for j in range(3))
                  for m in range(8)]
        weights = {c: "1/8" for c in combos}
        checks = []
        for i in range(8):
            checks.append({"id": f"b{i}",
                           "p_fail": {c: f"{i+1}/{2*(i+1)}" for c in combos}})
        nodes = [
            {"id": "g1", "op": "AND", "inputs": ["b0", "b1", "b2"]},
            {"id": "g2", "op": "OR", "inputs": ["b2", "b3"]},   # b2 共享
            {"id": "g3", "op": "AND", "inputs": ["b4", "b5"]},
            {"id": "g4", "op": "OR", "inputs": ["b6", "b7"]},
            {"id": "g5", "op": "AND", "inputs": ["g1", "g2"]},
            {"id": "g6", "op": "OR", "inputs": ["g3", "g4"]},
            {"id": "g7", "op": "AND", "inputs": ["g5", "b0"]},   # b0 共享
            {"id": "g8", "op": "OR", "inputs": ["g6", "g7"]},
            {"id": "g9", "op": "AND", "inputs": ["g8", "b7"]},
            {"id": "g10", "op": "OR", "inputs": ["g9", "g1"]},
            {"id": "g11", "op": "AND", "inputs": ["g10", "g4"]},
            {"id": "root", "op": "OR", "inputs": ["g11", "g7"]},
        ]
        data = {"factors": [{"id": f"f{i}"} for i in range(3)],
                "joint_weights": weights, "checks": checks,
                "nodes": nodes, "root": "root"}
        model = parse_input(data)
        report = build_report(model)
        prob = F(report["chain_failure_prob"]["fraction"])
        self.assertTrue(F("0") < prob < F("1"))
        self.assertEqual(len(report["factor_analysis"]), 3)
        self.assertEqual(len(report["disable_audit"]), 8)
        self.assertIsNone(report["state_reference_table"])  # 8 > 4，省略逐状态表
        shared = {s["check"]: s["reference_count"]
                  for s in report["shared_check_audit"]}
        self.assertEqual(shared.get("b0"), 2)
        self.assertEqual(shared.get("b2"), 2)


class TestCLI(unittest.TestCase):
    def _run(self, *extra_args):
        return subprocess.run(
            [sys.executable, "-I", str(ROOT / "ccf_chain.py"), *extra_args],
            capture_output=True, text=True, encoding="utf-8", check=False)

    def test_text_report_exit_zero(self):
        proc = self._run(str(EX / "B_common_cause.json"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("整链失效", proc.stdout)
        self.assertIn("1/2", proc.stdout)

    def test_json_report(self):
        proc = self._run(str(EX / "C_mutex_factors.json"), "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["chain_failure_prob"]["fraction"], "2/3")

    def test_bad_input_exit_code_two(self):
        bad = ROOT / ".runtime-tmp" / "bad_weights.json"
        bad.parent.mkdir(exist_ok=True)
        bad.write_text(json.dumps({
            "factors": [{"id": "f1"}],
            "joint_weights": {"0": "1/2"},  # 缺项
            "checks": [{"id": "b1", "p_fail": {"0": "0", "1": "1"}}],
            "nodes": [{"id": "root", "op": "OR", "inputs": ["b1"]}],
            "root": "root",
        }), encoding="utf-8")
        proc = self._run(str(bad))
        self.assertEqual(proc.returncode, 2)
        self.assertIn("拒绝", proc.stderr)
        self.assertIn("残差", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
