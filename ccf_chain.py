# -*- coding: utf-8 -*-
"""
应急防护链共因失效（CCF）风险推算 —— 精确分数实现。

模型约定
--------
1. 至多 3 个二值共因因子，其联合分布由 joint_weights 显式给出：必须覆盖全部
   2^k 个因子组合，权重为有理数、落在 [0,1] 且总和恰为 1，否则拒绝输入并报告
   残差（含互斥因子的 0 权重组合，也必须显式列出）。
2. 至多 8 个基础检查：给定因子组合 c 后彼此条件独立，失效概率 q_b(c) 为有理数。
3. 至多 12 个复合节点：AND（全部输入失效才失效）/ OR（任一输入失效即失效），
   整体构成有向无环图（DAG）。
4. 同一基础检查 id 被多个节点引用时，复用同一次伯努利抽样结果，绝不当成多个
   独立事件；不同 id 的检查即便概率表完全相同，也是两个独立来源。

全程使用 fractions.Fraction 精确计算，输出精确分数并附有限小数对照。

命令行：
    python -I ccf_chain.py input.json            # 中文文本报告
    python -I ccf_chain.py input.json --json     # 机器可读 JSON
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from typing import Any

MAX_FACTORS = 3
MAX_CHECKS = 8
MAX_NODES = 12
STATE_TABLE_LIMIT = 4  # 逐状态参考表仅在基础检查数 <= 4 时提供


class InputError(ValueError):
    """输入不满足模型约定时抛出，消息为可审计的中文说明。"""


# --------------------------------------------------------------------------- #
# 解析与校验
# --------------------------------------------------------------------------- #
def _parse_fraction(value: Any, where: str) -> Fraction:
    """把 '1/2'、'0.25'、整数等解析为 Fraction；拒绝二进制浮点与非法值。"""
    if isinstance(value, bool):
        raise InputError(f"{where} 不能是布尔值")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        raise InputError(f"{where} 不接受二进制浮点，请改用分数字符串（如 '1/3'）")
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise InputError(f"{where} 不是合法有理数: {value!r}") from exc
    raise InputError(f"{where} 类型无法解析为有理数: {value!r}")


def _check_range(prob: Fraction, where: str) -> None:
    if prob < 0 or prob > 1:
        raise InputError(f"{where} 概率越界（须在 [0,1]）: {prob}")


def _all_combos(k: int):
    """按因子顺序枚举全部 2^k 个 0/1 组合元组。"""
    for bits in range(1 << k):
        yield tuple((bits >> (k - 1 - i)) & 1 for i in range(k))


def _combo_key(combo: tuple[int, ...]) -> str:
    return "".join(str(b) for b in combo)


def parse_input(data: dict) -> dict:
    """解析并严格校验输入 JSON，返回规范化后的模型字典。"""
    if not isinstance(data, dict):
        raise InputError("顶层必须是 JSON 对象")

    # --- 因子 ---------------------------------------------------------------
    factors_raw = data.get("factors", [])
    if not isinstance(factors_raw, list):
        raise InputError("factors 必须是列表")
    if len(factors_raw) > MAX_FACTORS:
        raise InputError(f"二值共因因子最多 {MAX_FACTORS} 个，收到 {len(factors_raw)} 个")
    factors: list[str] = []
    for item in factors_raw:
        if not isinstance(item, dict) or "id" not in item:
            raise InputError("每个因子须为含 id 的对象")
        fid = str(item["id"])
        if fid in factors:
            raise InputError(f"因子 id 重复: {fid}")
        factors.append(fid)
    k = len(factors)
    combos = list(_all_combos(k))

    # --- 联合权重：缺项、多项、越界、总和不为 1 一律拒绝 --------------------
    weights_raw = data.get("joint_weights", {} if k else {_combo_key(()): "1"})
    if isinstance(weights_raw, list):  # 兼容 [{"combo":"01","weight":"1/4"}, ...]
        parsed_pairs = []
        for item in weights_raw:
            if not isinstance(item, dict) or "combo" not in item or "weight" not in item:
                raise InputError("joint_weights 列表项须含 combo 与 weight")
            parsed_pairs.append((str(item["combo"]), item["weight"]))
    elif isinstance(weights_raw, dict):
        parsed_pairs = list(weights_raw.items())
    else:
        raise InputError("joint_weights 必须是对象或列表")

    seen: set[str] = set()
    weights: dict[tuple[int, ...], Fraction] = {}
    malformed = None
    for key, raw_val in parsed_pairs:
        if not (isinstance(key, str) and len(key) == k and all(ch in "01" for ch in key)):
            malformed = key
            continue  # 先完成键集合检查，再统一报格式错误
        if key in seen:
            raise InputError(f"联合权重组合重复: {key}")
        seen.add(key)
        combo = tuple(int(ch) for ch in key)
        w = _parse_fraction(raw_val, f"联合权重[{key}]")
        _check_range(w, f"联合权重[{key}]")
        weights[combo] = w

    expected_keys = {_combo_key(c) for c in combos}
    missing = sorted(expected_keys - seen)
    extra = sorted(seen - expected_keys)
    if malformed is not None:
        raise InputError(f"联合权重键 {malformed!r} 非法，应为长度 {k} 的 0/1 串")
    total_weight = sum(weights.values(), Fraction(0))
    residual = Fraction(1) - total_weight
    if missing or extra:
        details = []
        if missing:
            details.append(f"缺项 {missing}")
        if extra:
            details.append(f"多余项 {extra}")
        details.append(f"当前权重和 = {total_weight}，残差 1 - 和 = {residual}")
        raise InputError("共因联合权重未覆盖全部 "
                         f"{1 << k} 个组合，拒绝输入：" + "；".join(details))
    if residual != 0:
        raise InputError(
            f"共因联合权重总和 = {total_weight} ≠ 1，拒绝输入；残差 1 - 和 = {residual}"
        )

    # --- 基础检查 -----------------------------------------------------------
    checks_raw = data.get("checks", [])
    if not isinstance(checks_raw, list) or not checks_raw:
        raise InputError("checks 必须是非空列表")
    if len(checks_raw) > MAX_CHECKS:
        raise InputError(f"基础检查最多 {MAX_CHECKS} 个，收到 {len(checks_raw)} 个")
    checks: list[str] = []
    q_table: dict[str, dict[tuple[int, ...], Fraction]] = {}
    for item in checks_raw:
        if not isinstance(item, dict) or "id" not in item:
            raise InputError("每个基础检查须为含 id 的对象")
        cid = str(item["id"])
        if cid in checks:
            raise InputError(f"基础检查 id 重复: {cid}")
        checks.append(cid)
        raw_p = item.get("p_fail")
        table: dict[tuple[int, ...], Fraction] = {}
        if isinstance(raw_p, dict) or isinstance(raw_p, list):
            pairs = ([(str(x["combo"]), x["value"]) for x in raw_p]
                     if isinstance(raw_p, list) else list(raw_p.items()))
            table_seen = set()
            for key, val in pairs:
                if not (isinstance(key, str) and len(key) == k
                        and all(ch in "01" for ch in key)):
                    raise InputError(f"检查 {cid} 的概率键 {key!r} 非法（长度应为 {k}）")
                if key in table_seen:
                    raise InputError(f"检查 {cid} 的概率组合重复: {key}")
                table_seen.add(key)
                p = _parse_fraction(val, f"检查 {cid} 的 p_fail[{key}]")
                _check_range(p, f"检查 {cid} 的 p_fail[{key}]")
                table[tuple(int(ch) for ch in key)] = p
            miss = sorted(expected_keys - table_seen)
            if miss:
                raise InputError(f"检查 {cid} 的条件概率表缺项: {miss}")
        else:
            p = _parse_fraction(raw_p, f"检查 {cid} 的 p_fail")
            _check_range(p, f"检查 {cid} 的 p_fail")
            for combo in combos:
                table[combo] = p  # 标量表示与因子组合无关的常数概率
        q_table[cid] = table

    # --- 复合节点 -----------------------------------------------------------
    nodes_raw = data.get("nodes", [])
    if not isinstance(nodes_raw, list) or not nodes_raw:
        raise InputError("nodes 必须是非空列表")
    if len(nodes_raw) > MAX_NODES:
        raise InputError(f"复合节点最多 {MAX_NODES} 个，收到 {len(nodes_raw)} 个")
    nodes: dict[str, tuple[str, list[str]]] = {}
    for item in nodes_raw:
        if not isinstance(item, dict) or "id" not in item or "op" not in item \
                or "inputs" not in item:
            raise InputError("每个复合节点须含 id/op/inputs")
        nid = str(item["id"])
        if nid in checks:
            raise InputError(f"节点 id 与基础检查冲突: {nid}")
        if nid in nodes:
            raise InputError(f"复合节点 id 重复: {nid}")
        op = str(item["op"]).upper()
        if op not in ("AND", "OR"):
            raise InputError(f"节点 {nid} 的 op 非法: {op}（仅支持 AND/OR）")
        inputs = item["inputs"]
        if not isinstance(inputs, list) or not inputs:
            raise InputError(f"节点 {nid} 的 inputs 必须是非空列表")
        inputs = [str(x) for x in inputs]
        nodes[nid] = (op, inputs)

    root = str(data.get("root", ""))
    if root not in nodes:
        raise InputError(f"根节点 {root!r} 不存在于 nodes 中")
    known = set(checks) | set(nodes)
    for nid, (_, inputs) in nodes.items():
        for ref in inputs:
            if ref not in known:
                raise InputError(f"节点 {nid} 引用了未知 id: {ref}")

    # --- DAG 环检测（DFS 三色）---------------------------------------------
    color: dict[str, int] = {nid: 0 for nid in nodes}
    stack: list[tuple[str, int]] = [(root, 0)]
    while stack:
        nid, idx = stack[-1]
        if nid not in nodes:  # 叶子（基础检查）
            stack.pop()
            continue
        inputs = nodes[nid][1]
        if idx == 0:
            color[nid] = 1
        if idx < len(inputs):
            stack[-1] = (nid, idx + 1)
            child = inputs[idx]
            if child in color:
                if color[child] == 1:
                    raise InputError(f"防护链存在环，拒绝输入（涉及 {child}）")
                if color[child] == 2:
                    continue
            stack.append((child, 0))
        else:
            color[nid] = 2
            stack.pop()

    return {
        "factors": factors,
        "weights": weights,
        "checks": checks,
        "q_table": q_table,
        "nodes": nodes,
        "root": root,
    }


# --------------------------------------------------------------------------- #
# 电路求值与精确概率
# --------------------------------------------------------------------------- #
def root_failed(model: dict, failed: set[str]) -> bool:
    """在给定基础检查失效集合下，求值根节点是否失效（memo 处理共享引用）。"""
    checks = set(model["checks"])
    nodes = model["nodes"]
    memo: dict[str, bool] = {}

    def evaluate(nid: str) -> bool:
        if nid in memo:
            return memo[nid]
        if nid in checks:
            value = nid in failed
        else:
            op, inputs = nodes[nid]
            child_values = [evaluate(x) for x in inputs]
            value = all(child_values) if op == "AND" else any(child_values)
        memo[nid] = value
        return value

    return evaluate(model["root"])


def chain_failure_prob(model: dict, forced_failed: frozenset[str] | None = None,
                       q_override: dict[str, dict[tuple, Fraction]] | None = None
                       ) -> Fraction:
    """
    整链失效概率（精确分数）。
    - 对每个因子组合 c（概率 w_c），基础检查条件独立；
    - 枚举全部 2^n 个检查状态，共享 id 在同一状态内只抽一次样；
    - forced_failed 中的检查在所有组合下固定失效（停用审计用）。
    """
    forced = forced_failed or frozenset()
    checks = model["checks"]
    n = len(checks)
    total = Fraction(0)
    for combo, w in model["weights"].items():
        if w == 0:
            continue
        qs = []
        for cid in checks:
            if cid in forced:
                qs.append(Fraction(1))
            elif q_override is not None:
                qs.append(q_override[cid][combo])
            else:
                qs.append(model["q_table"][cid][combo])
        for mask in range(1 << n):
            state_prob = Fraction(1)
            failed: set[str] = set()
            for j, cid in enumerate(checks):
                if (mask >> j) & 1:
                    state_prob *= qs[j]
                    failed.add(cid)
                else:
                    state_prob *= 1 - qs[j]
            if state_prob > 0 and root_failed(model, failed):
                total += w * state_prob
    return total


def state_reference_table(model: dict) -> list[dict]:
    """逐状态参考表（仅 n <= 4 时调用）：每个检查状态的精确概率与根节点结果。"""
    checks = model["checks"]
    n = len(checks)
    rows = []
    for mask in range(1 << n):
        # 位串按 checks 顺序展示：检查 j 对应位串第 j 位（左为高位）
        failed = {checks[j] for j in range(n)
                  if (mask >> (n - 1 - j)) & 1}
        prob = Fraction(0)
        for combo, w in model["weights"].items():
            if w == 0:
                continue
            state_prob = Fraction(1)
            for j, cid in enumerate(checks):
                q = model["q_table"][cid][combo]
                state_prob *= q if cid in failed else 1 - q
            prob += w * state_prob
        rows.append({
            "mask": mask,
            "bits": tuple(1 if cid in failed else 0 for cid in checks),
            "failed_checks": sorted(failed),
            "root_failed": root_failed(model, failed),
            "probability": prob,
        })
    return rows


# --------------------------------------------------------------------------- #
# 对照模型：忽略共因的独立基线、树遍历重复计数（演示两类典型误判）
# --------------------------------------------------------------------------- #
def marginal_fail_probs(model: dict) -> dict[str, Fraction]:
    """把共因因子积掉后的边缘失效概率 m_b = Σ_c w_c q_b(c)。"""
    out = {}
    for cid in model["checks"]:
        out[cid] = sum(
            (w * model["q_table"][cid][c] for c, w in model["weights"].items()),
            Fraction(0),
        )
    return out


def naive_independent_baseline(model: dict) -> Fraction:
    """
    误判模型一：忽略共因，用边缘概率把各检查当成互相独立的伯努利事件。
    电路结构（同一 id 的共享引用）仍然只抽一次样——本模型错在未固定共因，
    而不是错在结构共享。
    """
    marginals = marginal_fail_probs(model)
    checks = model["checks"]
    n = len(checks)
    total = Fraction(0)
    for mask in range(1 << n):
        prob = Fraction(1)
        failed: set[str] = set()
        for j, cid in enumerate(checks):
            if (mask >> j) & 1:
                prob *= marginals[cid]
                failed.add(cid)
            else:
                prob *= 1 - marginals[cid]
        if prob > 0 and root_failed(model, failed):
            total += prob
    return total


def tree_walk_shared_leaf_miscount(model: dict) -> Fraction:
    """
    误判模型二（审计演示用）：把每一次叶子引用都当作独立事件，按树直接递归
     AND: 乘积 / OR: 1-Π(1-p)。同一检查被引用两次时会被重复抽样，
    得出与真实共享电路不同的概率——用于证明“装备故障只影响两个地方”
    不能按两个独立来源计算。
    """
    marginals = marginal_fail_probs(model)
    nodes = model["nodes"]

    def prob(nid: str) -> Fraction:
        if nid in marginals:  # 每次访问叶子都按独立概率计——共享 id 在此被重复抽样
            return marginals[nid]
        op, inputs = nodes[nid]
        child_probs = [prob(x) for x in inputs]  # 无 memo：同一子树被多处引用时整体复制
        if op == "AND":
            return _product(child_probs)
        return Fraction(1) - _product([Fraction(1) - p for p in child_probs])

    return prob(model["root"])


def _product(values) -> Fraction:
    out = Fraction(1)
    for v in values:
        out *= v
    return out


# --------------------------------------------------------------------------- #
# 单一共因归因
# --------------------------------------------------------------------------- #
def combo_chain_failure(model: dict) -> dict[tuple[int, ...], Fraction]:
    """固定每个因子组合时的条件整链失效概率 P(根失效 | c)。"""
    checks = model["checks"]
    n = len(checks)
    result = {}
    for combo in model["weights"]:
        qs = [model["q_table"][cid][combo] for cid in checks]
        p_fail = Fraction(0)
        for mask in range(1 << n):
            state_prob = Fraction(1)
            failed: set[str] = set()
            for j, cid in enumerate(checks):
                if (mask >> j) & 1:
                    state_prob *= qs[j]
                    failed.add(cid)
                else:
                    state_prob *= 1 - qs[j]
            if state_prob > 0 and root_failed(model, failed):
                p_fail += state_prob
        result[combo] = p_fail
    return result


def factor_analysis(model: dict) -> list[dict]:
    """
    对每个共因因子 i 计算：
      - 边缘权重 P(F_i=0/1)
      - 条件整链失效 P(根失效 | F_i=0/1)
      - 只保留该因子为共因、其余因子积掉并假设独立时的整链失效概率
      - 解释分 = |单因子模型概率 - 忽略共因基线|
    因子按输入顺序（因子号）输出，并列时因子号小者优先。
    """
    factors = model["factors"]
    weights = model["weights"]
    cond_fail = combo_chain_failure(model)
    baseline = naive_independent_baseline(model)
    rows = []
    for i, fid in enumerate(factors):
        marginal_weight = {0: Fraction(0), 1: Fraction(0)}
        weighted_fail = {0: Fraction(0), 1: Fraction(0)}
        for combo, w in weights.items():
            bit = combo[i]
            marginal_weight[bit] += w
            weighted_fail[bit] += w * cond_fail[combo]
        conditional = {}
        for bit in (0, 1):
            conditional[bit] = (weighted_fail[bit] / marginal_weight[bit]
                                if marginal_weight[bit] > 0 else None)
        if conditional[0] is None:
            single_factor_prob = conditional[1]
        elif conditional[1] is None:
            single_factor_prob = conditional[0]
        else:
            single_factor_prob = (marginal_weight[0] * conditional[0]
                                  + marginal_weight[1] * conditional[1])
        rows.append({
            "factor_index": i,
            "factor": fid,
            "marginal_weight": marginal_weight,
            "conditional_chain_failure": conditional,
            "single_factor_model_prob": single_factor_prob,
            "explain_score": abs(single_factor_prob - baseline),
        })
    return rows


# --------------------------------------------------------------------------- #
# 停用审计与共享审计
# --------------------------------------------------------------------------- #
def reference_audit(model: dict) -> dict[str, dict]:
    """统计每个基础检查被哪些节点引用（含同一节点内的重复引用次数）。"""
    audit = {cid: {"referenced_by": [], "reference_count": 0} for cid in model["checks"]}
    for nid, (_, inputs) in model["nodes"].items():
        for ref in inputs:
            if ref in audit:
                audit[ref]["reference_count"] += 1
                if nid not in audit[ref]["referenced_by"]:
                    audit[ref]["referenced_by"].append(nid)
    return audit


def disable_audit(model: dict) -> list[dict]:
    """逐项停用基础检查（其全部引用固定为失败），给出停用前后的精确差值。"""
    base_prob = chain_failure_prob(model)
    refs = reference_audit(model)
    rows = []
    for cid in model["checks"]:
        disabled_prob = chain_failure_prob(
            model, forced_failed=frozenset({cid}))
        delta = disabled_prob - base_prob
        rows.append({
            "check": cid,
            "referenced_by": refs[cid]["referenced_by"],
            "reference_count": refs[cid]["reference_count"],
            "prob_after_disable": disabled_prob,
            "prob_before_disable": base_prob,
            "delta": delta,
        })
    return rows


def reachable_from_root(model: dict) -> set[str]:
    nodes = model["nodes"]
    seen: set[str] = set()
    stack = [model["root"]]
    while stack:
        nid = stack.pop()
        if nid in seen:
            continue
        seen.add(nid)
        if nid in nodes:
            stack.extend(nodes[nid][1])
    return seen


# --------------------------------------------------------------------------- #
# 汇总报告
# --------------------------------------------------------------------------- #
def _prob_dict(prob: Fraction) -> dict:
    return {"fraction": str(prob), "decimal": float(prob)}


def build_report(model: dict) -> dict:
    full_prob = chain_failure_prob(model)
    baseline = naive_independent_baseline(model)
    tree_miscount = tree_walk_shared_leaf_miscount(model)
    gap_signed = full_prob - baseline
    gap_abs = abs(gap_signed)

    factors_rows = factor_analysis(model)
    best = None
    if factors_rows:
        winner = max(
            factors_rows,
            # 分数高者胜；并列时因子号（输入下标）小者胜 -> 严格大于即可
            key=lambda r: (r["explain_score"], -r["factor_index"]),
        )
        if winner["explain_score"] > 0:
            best = {
                "factor": winner["factor"],
                "factor_index": winner["factor_index"],
                "explain_score": winner["explain_score"],
                "residual_gap": gap_abs - winner["explain_score"],
            }

    refs = reference_audit(model)
    shared_checks = [
        {"check": cid, "reference_count": info["reference_count"],
         "referenced_by": info["referenced_by"]}
        for cid, info in refs.items() if info["reference_count"] > 1
    ]

    reachable = reachable_from_root(model)
    warnings = []
    for cid in model["checks"]:
        if cid not in reachable:
            warnings.append(f"基础检查 {cid} 从根节点不可达，不影响整链概率")
    for nid in model["nodes"]:
        if nid not in reachable:
            warnings.append(f"复合节点 {nid} 从根节点不可达")

    n_checks = len(model["checks"])
    if n_checks <= STATE_TABLE_LIMIT:
        states = state_reference_table(model)
    else:
        states = None

    return {
        "root": model["root"],
        "n_factors": len(model["factors"]),
        "n_checks": n_checks,
        "n_nodes": len(model["nodes"]),
        "chain_failure_prob": _prob_dict(full_prob),
        "naive_independent_baseline": _prob_dict(baseline),
        "risk_gap": {
            "signed_full_minus_naive": _prob_dict(gap_signed),
            "absolute": _prob_dict(gap_abs),
        },
        "tree_walk_shared_leaf_miscount": _prob_dict(tree_miscount),
        "factor_analysis": [
            {
                "factor": r["factor"],
                "factor_index": r["factor_index"],
                "marginal_weight": {str(b): str(w) for b, w in
                                    r["marginal_weight"].items()},
                "conditional_chain_failure": {
                    str(b): (None if p is None else str(p))
                    for b, p in r["conditional_chain_failure"].items()},
                "single_factor_model_prob": str(r["single_factor_model_prob"]),
                "explain_score": str(r["explain_score"]),
            } for r in factors_rows
        ],
        "best_single_common_cause": (
            None if best is None else {
                "factor": best["factor"],
                "explain_score": str(best["explain_score"]),
                "residual_gap": str(best["residual_gap"]),
            }),
        "disable_audit": [
            {
                "check": r["check"],
                "referenced_by": r["referenced_by"],
                "reference_count": r["reference_count"],
                "prob_before_disable": str(r["prob_before_disable"]),
                "prob_after_disable": str(r["prob_after_disable"]),
                "delta": str(r["delta"]),
            } for r in disable_audit(model)
        ],
        "shared_check_audit": shared_checks,
        "state_reference_table": (
            None if states is None else [
                {
                    "mask": row["mask"],
                    "bits": "".join(str(b) for b in row["bits"]),
                    "failed_checks": row["failed_checks"],
                    "root_failed": row["root_failed"],
                    "probability": str(row["probability"]),
                } for row in states
            ]),
        "state_table_note": (
            f"基础检查数 {n_checks} > {STATE_TABLE_LIMIT}，按约定不提供逐状态参考表"
            if states is None else f"基础检查数 {n_checks} <= {STATE_TABLE_LIMIT}，逐状态枚举"),
        "warnings": warnings,
    }


def render_text(report: dict) -> str:
    lines = []
    lines.append("=" * 68)
    lines.append("应急防护链共因失效（CCF）风险报告")
    lines.append(
        f"根节点 {report['root']} | 因子 {report['n_factors']} 个 | "
        f"基础检查 {report['n_checks']} 个 | 复合节点 {report['n_nodes']} 个")
    lines.append("=" * 68)

    lines.append("[1] 整链失效概率（精确分数，全模型含共因与共享引用）")
    lines.append(f"    P(整链失效) = {report['chain_failure_prob']['fraction']}"
                 f"  ≈ {report['chain_failure_prob']['decimal']:.12g}")

    lines.append("[2] 风险差距与两类误判对照")
    lines.append(f"    忽略共因的独立基线 P_naive = "
                 f"{report['naive_independent_baseline']['fraction']}"
                 f"  ≈ {report['naive_independent_baseline']['decimal']:.12g}")
    gap = report["risk_gap"]
    lines.append(f"    风险差距 P_full - P_naive = "
                 f"{gap['signed_full_minus_naive']['fraction']}"
                 f"（绝对值 {gap['absolute']['fraction']}）")
    lines.append(f"    审计演示-把共享叶子当独立事件的树遍历错误结果 = "
                 f"{report['tree_walk_shared_leaf_miscount']['fraction']}"
                 f"（仅用于暴露误判，不是有效模型）")

    lines.append("[3] 单一共因归因（按因子号排列，并列取因子号小者）")
    if not report["factor_analysis"]:
        lines.append("    输入未声明共因因子，无归因对象。")
    for r in report["factor_analysis"]:
        cond = r["conditional_chain_failure"]
        lines.append(
            f"    {r['factor']}: 边缘权重 P(0)={r['marginal_weight']['0']}, "
            f"P(1)={r['marginal_weight']['1']} | "
            f"条件整链失效 P(失效|0)={cond['0']}, P(失效|1)={cond['1']} | "
            f"单因子模型={r['single_factor_model_prob']} | "
            f"解释分={r['explain_score']}")
    best = report["best_single_common_cause"]
    if best is None:
        lines.append("    最佳单一共因：无（风险差距为 0 或无任何单因子可解释）")
    else:
        lines.append(
            f"    最佳单一共因：{best['factor']}，解释分 {best['explain_score']}，"
            f"未解释残差 {best['residual_gap']}")

    lines.append("[4] 停用审计（该检查全部引用固定为失效）")
    for r in report["disable_audit"]:
        refs = ", ".join(r["referenced_by"])
        lines.append(
            f"    {r['check']}: 引用点 [{refs}]，共 {r['reference_count']} 次引用 | "
            f"停用前 {r['prob_before_disable']} -> 停用后 {r['prob_after_disable']} | "
            f"Δ = {r['delta']}")

    lines.append("[5] 共享检查审计（同一 id 多处引用 = 同一装备/同一次抽样）")
    if not report["shared_check_audit"]:
        lines.append("    无被多次引用的基础检查；不同 id 即使概率表相同也是独立来源。")
    for s in report["shared_check_audit"]:
        lines.append(
            f"    {s['check']} 被引用 {s['reference_count']} 次，"
            f"引用节点: {', '.join(s['referenced_by'])}（复用同一结果，非独立事件）")

    lines.append(f"[6] 逐状态参考表（{report['state_table_note']}）")
    table = report["state_reference_table"]
    if table is None:
        lines.append("    （略）")
    else:
        for row in table:
            check_ids = _report_check_ids(report)
            marks = ", ".join(
                f"{cid}={'F' if bit == '1' else 'OK'}"
                for cid, bit in zip(check_ids, row["bits"]))
            lines.append(
                f"    {row['bits']}  根={'失效' if row['root_failed'] else '正常'}  "
                f"P={row['probability']}  [{marks}]")

    if report["warnings"]:
        lines.append("[7] 校验警告")
        for w in report["warnings"]:
            lines.append(f"    - {w}")
    return "\n".join(lines)


def _report_check_ids(report: dict) -> list[str]:
    """从停用审计行恢复检查顺序（与输入一致）。"""
    return [r["check"] for r in report["disable_audit"]]


def main(argv: list[str]) -> int:
    # Windows 控制台默认 GBK，统一重配为 UTF-8 以正确显示中文报告
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    path = argv[1]
    as_json = "--json" in argv[2:]
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        model = parse_input(data)
        report = build_report(model)
    except InputError as exc:
        print(f"输入被拒绝：{exc}", file=sys.stderr)
        return 2
    except FileNotFoundError:
        print(f"找不到输入文件: {path}", file=sys.stderr)
        return 2
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
