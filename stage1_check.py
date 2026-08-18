"""第一阶段命令行验证：Bezier 曲面求值与主曲率计算。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bezier_surface import is_clamped_bezier_knot_vector, load_sur


def fmt_vector(value: np.ndarray) -> str:
    array = np.asarray(value, dtype=float)
    return np.array2string(array, precision=12, suppress_small=False)


def print_surface_summary(surface) -> None:
    count_u, count_v = surface.shape
    print("=== 文件格式解析 ===")
    print(f"控制点个数: {count_u} x {count_v}")
    print(f"曲面次数: {surface.degree_u} x {surface.degree_v}")
    print(f"u 方向节点向量: {fmt_vector(surface.knot_u)}")
    print(f"v 方向节点向量: {fmt_vector(surface.knot_v)}")
    print(
        "u 方向节点向量是否为 Bezier 夹持形式:",
        is_clamped_bezier_knot_vector(surface.knot_u, surface.degree_u),
    )
    print(
        "v 方向节点向量是否为 Bezier 夹持形式:",
        is_clamped_bezier_knot_vector(surface.knot_v, surface.degree_v),
    )
    print("控制点行格式: x y z w")
    print("控制点排列: P[i,j]，行优先，j 变化最快")
    print("所有权重是否都为 1:", bool(np.allclose(surface.weights, 1.0)))
    print()

    print("=== 控制点网格 ===")
    for i in range(count_u):
        for j in range(count_v):
            p = surface.control_points[i, j]
            w = surface.weights[i, j]
            print(f"P[{i},{j}] = {fmt_vector(p)}, w = {w:.12g}")
    print()


def print_curvature_report(surface, u: float, v: float) -> None:
    q = surface.differential_quantities(u, v)

    print(f"=== u={u:.12g}, v={v:.12g} 处的微分几何量 ===")
    for name in ["S", "Su", "Sv", "Suu", "Suv", "Svv", "normal"]:
        print(f"{name} = {fmt_vector(q[name])}")

    print()
    print("第一基本形式系数:")
    print(f"E = {float(q['E']):.12g}")
    print(f"F = {float(q['F']):.12g}")
    print(f"G = {float(q['G']):.12g}")
    print(f"I =\n{fmt_vector(q['I'])}")

    print()
    print("第二基本形式系数:")
    print(f"e = {float(q['e']):.12g}")
    print(f"f = {float(q['f']):.12g}")
    print(f"g = {float(q['g']):.12g}")
    print(f"II =\n{fmt_vector(q['II'])}")

    print()
    print(f"形状算子 =\n{fmt_vector(q['shape_operator'])}")
    print(f"k1 = {float(q['k1']):.12g}")
    print(f"k2 = {float(q['k2']):.12g}")

    print()
    print("=== 可信性检查 ===")
    print(f"k1 >= k2: {bool(float(q['k1']) >= float(q['k2']))}")
    print(f"||Su x Sv|| = {float(q['normal_cross_norm']):.12g}")
    print(f"det(I) = {float(q['det_I']):.12g}")
    finite = all(np.all(np.isfinite(np.asarray(value))) for value in q.values())
    print(f"所有输出是否都是有限数值: {finite}")
    print(f"单位法向量长度 = {np.linalg.norm(q['normal']):.12g}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="第一阶段：计算三次 Bezier 曲面的曲面点、导数和主曲率。"
    )
    parser.add_argument(
        "--file",
        default="BezierSur.sur",
        help="输入 .sur 文件路径，默认 BezierSur.sur",
    )
    parser.add_argument("--u", type=float, default=0.5, help="u 参数，范围 [0,1]")
    parser.add_argument("--v", type=float, default=0.5, help="v 参数，范围 [0,1]")
    args = parser.parse_args()

    surface = load_sur(Path(args.file))
    print_surface_summary(surface)
    print_curvature_report(surface, args.u, args.v)


if __name__ == "__main__":
    main()
