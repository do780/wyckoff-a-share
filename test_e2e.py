"""E2E 全路径测试 v2 — 基于 YAML 测试套件实现.

覆盖 A(环境) + B(工作流) + C(一致性) + D(回归) 四大类.
"""

import sys
sys.path.insert(0, ".")

from engine.workflow import run_workflow
from engine.types import Phase

# ─── 测试标的 ──────────────────────────────────────────────────────────
STOCKS = [
    # A. 环境分类
    ("002475.SZ", "歌尔股份",  "A1 ADX>40 TRENDING"),
    ("000858.SZ", "五粮液",    "A2 ADX>30+consistency TRENDING"),
    ("600030.SH", "中信证券",  "A3 ADX 25-30 TRENDING"),
    ("300750.SZ", "宁德时代",  "A4 ADX 25-30 directional TRENDING"),
    ("600519.SH", "贵州茅台",  "A6 TRADING_RANGE"),
    ("000063.SZ", "中兴通讯",  "A7 VOLATILE_NOISY (neutral+high ADX)"),
    # B. 工作流路径
    ("002475.SZ", "歌尔股份",  "B1 Pre-gate MARKUP (ADX>40)"),
    ("600030.SH", "中信证券",  "B4 TRENDING+bearish MARKDOWN"),
    ("000001.SZ", "平安银行",  "B5 TRENDING+continuation"),
    ("600276.SH", "恒瑞医药",  "B8 TR quality noise"),
    ("600900.SH", "长江电力",  "B10 AMBIGUOUS"),
    ("002714.SZ", "牧原股份",  "B8 NON_WYCKOFF_RANGE"),
    # 随机覆盖
    ("000002.SZ", "万科A",     "随机-地产"),
    ("601318.SH", "中国平安",  "随机-VOLATILE_NOISY"),
    ("688981.SH", "中芯国际",  "随机-半导体-MARKUP"),
    ("300059.SZ", "东方财富",  "随机-券商-MARKDOWN"),
    ("002415.SZ", "海康威视",  "随机-安防-trend_consolidation"),
    ("600887.SH", "伊利股份",  "随机-食品-MARKDOWN"),
    ("601888.SH", "中国中免",  "随机-消费-MARKDOWN"),
    ("002352.SZ", "顺丰控股",  "随机-物流-MARKDOWN"),
]

# ─── 一致性规则 ────────────────────────────────────────────────────────
DOWNTREND_BAD_STRUCT = {"trend_pullback", "true_accumulation", "re_accumulation", "accumulation"}
UPTREND_BAD_STRUCT = {"trend_decline", "distribution", "re_distribution"}


def check_all(code, name, o):
    """运行全部 C1-C8 一致性检查 + D 回归检查."""
    issues = []
    p = o.phase
    trend = o.trend
    inv = o.invalidation
    eff = o.effect
    wc = o.weekly_context
    env = o.market_environment

    # ─── C1: 方向-结构一致 ─────────────────────────────────────────
    if p and trend:
        if trend.direction == "downtrend" and p.structure_type in DOWNTREND_BAD_STRUCT:
            issues.append(f"C1 downtrend 但 structure={p.structure_type}")
        if trend.direction == "uptrend" and p.structure_type in UPTREND_BAD_STRUCT:
            issues.append(f"C1 uptrend 但 structure={p.structure_type}")

    # ─── C3: 目标价方向 ────────────────────────────────────────────
    if eff and o.trading_range and o.trading_range.found and p:
        if p.current in (Phase.MARKUP.value, Phase.ACCUMULATION.value):
            if eff.conservative <= eff.breakout_price > 0:
                issues.append(f"C3 MARKUP conservative({eff.conservative})<=breakout({eff.breakout_price})")
        elif p.current in (Phase.MARKDOWN.value, Phase.DISTRIBUTION.value):
            if eff.conservative >= eff.breakout_price > 0:
                issues.append(f"C3 MARKDOWN conservative({eff.conservative})>=breakout({eff.breakout_price})")

    # ─── C4: 失效位非零 ────────────────────────────────────────────
    if inv and inv.status == "active" and inv.price <= 0:
        issues.append(f"C4 失效位=0 但 status=active")

    # ─── C5: 置信度范围 ────────────────────────────────────────────
    if p and not (0.0 <= p.confidence <= 1.0):
        issues.append(f"C5 confidence={p.confidence} 越界")

    # ─── C6: 置信度轴 ──────────────────────────────────────────────
    if p and p.confidence_axes:
        ca = p.confidence_axes
        if not (0.0 <= ca.structure_clarity <= 1.0):
            issues.append(f"C6 clarity={ca.structure_clarity}")
        if not (-1.0 <= ca.directional_bias <= 1.0):
            issues.append(f"C6 bias={ca.directional_bias}")
        if not (0.0 <= ca.wyckoff_validity <= 1.0):
            issues.append(f"C6 wyckoff={ca.wyckoff_validity}")

    # ─── C7: 周线惩罚 ──────────────────────────────────────────────
    if wc and wc.risk == "高" and p and p.confidence > 0.7:
        issues.append(f"C7 weekly risk=高 conf={p.confidence}>0.7")

    # ─── C8: 进度非负 ──────────────────────────────────────────────
    if eff and eff.progress_pct < 0:
        issues.append(f"C8 progress={eff.progress_pct}<0")

    # ─── D1: 结构标签不与趋势矛盾 ─────────────────────────────────
    # (同 C1, 额外检查 MARKDOWN 不应叫 trend_pullback)
    if p and trend and p.current == Phase.MARKDOWN.value:
        if trend.direction == "downtrend" and p.structure_type == "trend_pullback":
            issues.append("D1 REG1 MARKDOWN+downtrend 但 structure=trend_pullback")

    # ─── D3: 目标达成自动过期 ─────────────────────────────────────
    if inv and eff and eff.progress_pct >= 99.0 and not inv.triggered:
        if inv.status == "active":
            issues.append(f"D3 REG3 progress={eff.progress_pct}% 但 invalidation 仍 active")

    return issues


def test_stock(code, name, tag):
    """测试单只股票."""
    try:
        o = run_workflow(code, lookback_days=365, use_cache=False, enable_llm=False)
    except Exception as e:
        return {"code": code, "name": name, "status": f"ERROR: {e}"}, [f"运行异常: {e}"]

    p = o.phase
    trend = o.trend
    env = o.market_environment
    inv = o.invalidation
    eff = o.effect
    wc = o.weekly_context

    result = {
        "code": code, "name": name,
        "status": o.status,
        "env": env.environment if env else "N/A",
        "adx": env.adx_14 if env else 0,
        "consistency": env.trend_consistency if env else 0,
        "direction": trend.direction if trend else "N/A",
        "strength": trend.strength if trend else "N/A",
        "phase": p.current if p else "N/A",
        "structure": p.structure_type if p else "N/A",
        "confidence": p.confidence if p else 0,
        "level": p.confidence_level if p else "N/A",
        "inv_status": inv.status if inv else "N/A",
        "inv_price": inv.price if inv else 0,
        "progress": eff.progress_pct if eff else -1,
        "weekly_risk": wc.risk if wc else "N/A",
    }
    issues = check_all(code, name, o)
    return result, issues


def main():
    all_issues = []
    env_counts = {}
    phase_counts = {}
    status_counts = {}
    pass_count = 0
    fail_count = 0

    print("=" * 90)
    print("  Wyckoff 结构识别系统 - E2E 全路径测试 v2")
    print("=" * 90)

    for code, name, tag in STOCKS:
        result, issues = test_stock(code, name, tag)
        status = result["status"]
        is_error = "ERROR" in status

        env_counts[result["env"]] = env_counts.get(result["env"], 0) + 1
        if result["phase"] != "N/A":
            phase_counts[result["phase"]] = phase_counts.get(result["phase"], 0) + 1
        status_counts[status] = status_counts.get(status, 0) + 1

        if issues:
            fail_count += 1
            marker = "FAIL"
        elif is_error:
            fail_count += 1
            marker = "ERR "
        else:
            pass_count += 1
            marker = " OK "

        print(f"\n[{marker}] {code} {name:8s} | {tag}")
        if is_error:
            print(f"       {status}")
        else:
            print(f"       env={result['env']}({result['adx']:.1f}) "
                  f"trend={result['direction']}/{result['strength']} "
                  f"phase={result['phase']} struct={result['structure']}")
            print(f"       conf={result['confidence']:.2f}({result['level']}) "
                  f"inv={result['inv_status']}@{result['inv_price']} "
                  f"prog={result['progress']:.1f}% risk={result['weekly_risk']}")
        for iss in issues:
            print(f"       >>> {iss}")
            all_issues.append((code, name, iss))

    # ─── 汇总 ─────────────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("  汇总")
    print("=" * 90)
    print(f"\n  通过: {pass_count}  失败: {fail_count}  总计: {pass_count + fail_count}")

    print(f"\n  环境分布: {', '.join(f'{k}={v}' for k,v in sorted(env_counts.items()))}")
    print(f"  阶段分布: {', '.join(f'{k}={v}' for k,v in sorted(phase_counts.items()))}")

    # 分支覆盖
    expected_envs = {"trending", "trading_range", "volatile_noisy"}
    expected_phases = {"MARKDOWN", "MARKUP", "TREND_CONTINUATION_CONSOLIDATION",
                       "ACCUMULATION", "DISTRIBUTION", "AMBIGUOUS", "NON_WYCKOFF_RANGE"}
    actual_phases = set(phase_counts.keys())

    print(f"\n  分支覆盖:")
    print(f"    环境: {set(env_counts.keys()) & expected_envs}/{expected_envs} "
          f"缺: {expected_envs - set(env_counts.keys()) or '无'}")
    print(f"    阶段: {actual_phases & expected_phases}/{expected_phases} "
          f"缺: {expected_phases - actual_phases or '无'}")

    if all_issues:
        print(f"\n  问题清单 ({len(all_issues)} 个):")
        for code, name, iss in all_issues:
            print(f"    [{code} {name}] {iss}")
    else:
        print(f"\n  全部通过，无一致性问题")

    return fail_count


if __name__ == "__main__":
    sys.exit(0 if main() == 0 else 1)
