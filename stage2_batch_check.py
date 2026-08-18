"""第二阶段批量验证：在多个 (u,v) 参数点检查主曲率数值。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from bezier_surface import EPSILON, load_sur


DEFAULT_POINTS: Sequence[Tuple[float, float]] = (
    (0.1, 0.1),
    (0.5, 0.5),
    (0.9, 0.9),
    (0.2, 0.7),
)


def parse_point(text: str) -> Tuple[float, float]:
    """把命令行中的 'u,v' 文本解析成一个参数点。"""
    parts = text.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("参数点格式应为 u,v，例如 0.5,0.5")
    try:
        u = float(parts[0])
        v = float(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("u 和 v 必须是数字") from exc
    return u, v


def values_are_finite(values: Iterable[np.ndarray]) -> bool:
    """检查一组输出中是否全部为有限数值，排除 NaN 和 Inf。"""
    return all(np.all(np.isfinite(np.asarray(value))) for value in values)


def check_one_point(surface, u: float, v: float) -> Tuple[bool, str, float, float]:
    """计算一个参数点的主曲率，并给出数值状态。

    返回值含义：
    ok: 该点是否通过检查
    message: 检查说明
    k1, k2: 主曲率；若计算失败则为 NaN
    """
    try:
        q = surface.differential_quantities(u, v)
    except Exception as exc:  # noqa: BLE001 - 这里需要逐点报告任意计算异常
        return False, f"计算异常：{exc}", float("nan"), float("nan")

    finite = values_are_finite(q.values())
    normal_cross_norm = float(q["normal_cross_norm"])
    det_i = float(q["det_I"])
    k1 = float(q["k1"])
    k2 = float(q["k2"])

    problems: List[str] = []
    if not finite:
        problems.append("存在 NaN 或 Inf")
    if normal_cross_norm < EPSILON:
        problems.append("Su x Sv 过小，法向量可能退化")
    if abs(det_i) < EPSILON:
        problems.append("det(I) 过小，第一基本形式可能不可逆")
    if k1 < k2:
        problems.append("主曲率排序不满足 k1 >= k2")

    if problems:
        return False, "；".join(problems), k1, k2
    return True, "正常", k1, k2


def print_batch_report(surface, points: Sequence[Tuple[float, float]]) -> bool:
    """打印多个参数点的主曲率表格，返回整体是否全部通过。"""
    print("=== 第二阶段：多个参数点主曲率检查 ===")
    print(f"{'u':>8} {'v':>8} {'k1':>18} {'k2':>18} {'状态':>8} 说明")
    print("-" * 82)

    all_ok = True
    for u, v in points:
        ok, message, k1, k2 = check_one_point(surface, u, v)
        all_ok = all_ok and ok
        status = "通过" if ok else "异常"
        print(f"{u:8.4f} {v:8.4f} {k1:18.10f} {k2:18.10f} {status:>8} {message}")

    print("-" * 82)
    print("总体结果:", "全部通过" if all_ok else "存在异常，请查看上表")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(
        description="第二阶段：自动检查多个 (u,v) 参数点的主曲率数值。"
    )
    parser.add_argument(
        "--file",
        default="BezierSur.sur",
        help="输入 .sur 文件路径，默认 BezierSur.sur",
    )
    parser.add_argument(
        "--point",
        action="append",
        type=parse_point,
        help="额外或自定义参数点，格式 u,v；可重复传入",
    )
    args = parser.parse_args()

    points = tuple(args.point) if args.point else DEFAULT_POINTS
    surface = load_sur(Path(args.file))
    all_ok = print_batch_report(surface, points)
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
