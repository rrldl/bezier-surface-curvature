"""Bezier 曲面求值与主曲率计算。

这个模块对应第一阶段的核心数学代码：

BezierSur.sur -> 控制点网格 -> S(u,v)、导数 -> 主曲率。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np


EPSILON = 1e-12


def bernstein_basis(degree: int, t: float) -> np.ndarray:
    """返回所有 Bernstein 基函数 B_i^degree(t) 的值。

    数学意义：Bezier 曲线和曲面就是用这些标量权重混合控制点。
    对三次情形，返回 [B0^3, B1^3, B2^3, B3^3]。
    """
    t = float(t)
    return np.array(
        [
            comb(degree, i) * (t**i) * ((1.0 - t) ** (degree - i))
            for i in range(degree + 1)
        ],
        dtype=float,
    )


def bernstein_derivative_basis(
    degree: int, t: float, derivative_order: int
) -> np.ndarray:
    """返回每个 Bernstein 基函数的 k 阶导数 d^k/dt^k B_i^degree(t)。

    这里使用 Bernstein 基函数的标准求导恒等式：
    d B_i^n / dt = n * (B_{i-1}^{n-1} - B_i^{n-1}).
    二阶导数就是在一阶导数基础上继续应用一次该恒等式。
    """
    if derivative_order < 0:
        raise ValueError("derivative_order 必须是非负整数")
    if derivative_order > degree:
        return np.zeros(degree + 1, dtype=float)
    if derivative_order == 0:
        return bernstein_basis(degree, t)

    lower = bernstein_derivative_basis(degree - 1, t, derivative_order - 1)
    result = np.zeros(degree + 1, dtype=float)
    for i in range(degree + 1):
        left = lower[i - 1] if i - 1 >= 0 else 0.0
        right = lower[i] if i < len(lower) else 0.0
        result[i] = degree * (left - right)
    return result


@dataclass
class BezierSurface:
    """张量积 Bezier 曲面，支持 .sur 文件中的有理权重。

    control_points[i, j] 存储欧氏空间控制点 P_ij = (x, y, z)。
    weights[i, j] 存储 .sur 文件中的 w_ij。若所有权重都是 1，
    曲面就是普通三次 Bezier 曲面；若存在非 1 权重，则按齐次坐标
    投影方式计算有理 Bezier 曲面。
    """

    degree_u: int
    degree_v: int
    knot_u: np.ndarray
    knot_v: np.ndarray
    control_points: np.ndarray
    weights: np.ndarray

    @property
    def shape(self) -> Tuple[int, int]:
        return self.control_points.shape[:2]

    @property
    def homogeneous_points(self) -> np.ndarray:
        xyz = self.control_points * self.weights[..., None]
        return np.concatenate([xyz, self.weights[..., None]], axis=2)

    def _check_parameter(self, u: float, v: float) -> None:
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            raise ValueError("该 Bezier 曲面片要求 u 和 v 都在 [0, 1] 内")

    def _homogeneous_derivative(self, u: float, v: float, du: int, dv: int) -> np.ndarray:
        """计算齐次曲面 H(u,v) 的某个偏导数。

        H(u,v) = sum_i sum_j B_i(u) B_j(v) [w_ij*x_ij, w_ij*y_ij, w_ij*z_ij, w_ij].
        """
        bu = bernstein_derivative_basis(self.degree_u, u, du)
        bv = bernstein_derivative_basis(self.degree_v, v, dv)
        return np.einsum("i,j,ijc->c", bu, bv, self.homogeneous_points)

    def _rational_derivatives(self, u: float, v: float) -> Dict[str, np.ndarray]:
        """计算三维曲面点、一阶偏导和二阶偏导。

        .sur 文件存储的是 x y z w。先计算齐次曲面 H = (A, h)，
        再投影得到 S = A / h。由 A = h*S 求导可得：

        S_a  = (A_a - h_a*S) / h
        S_ab = (A_ab - h_ab*S - h_a*S_b - h_b*S_a) / h
        """
        self._check_parameter(u, v)

        h00 = self._homogeneous_derivative(u, v, 0, 0)
        h10 = self._homogeneous_derivative(u, v, 1, 0)
        h01 = self._homogeneous_derivative(u, v, 0, 1)
        h20 = self._homogeneous_derivative(u, v, 2, 0)
        h11 = self._homogeneous_derivative(u, v, 1, 1)
        h02 = self._homogeneous_derivative(u, v, 0, 2)

        a = h00[:3]
        w = h00[3]
        if abs(w) < EPSILON:
            raise ValueError("齐次权重过于接近 0，无法投影到三维空间")

        s = a / w

        au, wu = h10[:3], h10[3]
        av, wv = h01[:3], h01[3]
        auu, wuu = h20[:3], h20[3]
        auv, wuv = h11[:3], h11[3]
        avv, wvv = h02[:3], h02[3]

        su = (au - wu * s) / w
        sv = (av - wv * s) / w
        suu = (auu - wuu * s - 2.0 * wu * su) / w
        suv = (auv - wuv * s - wu * sv - wv * su) / w
        svv = (avv - wvv * s - 2.0 * wv * sv) / w

        return {
            "S": s,
            "Su": su,
            "Sv": sv,
            "Suu": suu,
            "Suv": suv,
            "Svv": svv,
        }

    def evaluate(self, u: float, v: float) -> np.ndarray:
        """返回曲面点 S(u,v)。"""
        return self._rational_derivatives(u, v)["S"]

    def derivative_u(self, u: float, v: float) -> np.ndarray:
        """返回 Su，即 u 方向切向量。"""
        return self._rational_derivatives(u, v)["Su"]

    def derivative_v(self, u: float, v: float) -> np.ndarray:
        """返回 Sv，即 v 方向切向量。"""
        return self._rational_derivatives(u, v)["Sv"]

    def second_derivatives(
        self, u: float, v: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回二阶偏导 Suu、Suv、Svv。"""
        d = self._rational_derivatives(u, v)
        return d["Suu"], d["Suv"], d["Svv"]

    def differential_quantities(self, u: float, v: float) -> Dict[str, np.ndarray]:
        """返回 (u, v) 处的全部微分几何量。"""
        d = self._rational_derivatives(u, v)
        su = d["Su"]
        sv = d["Sv"]
        suu = d["Suu"]
        suv = d["Suv"]
        svv = d["Svv"]

        normal_unnormalized = np.cross(su, sv)
        normal_norm = np.linalg.norm(normal_unnormalized)
        if normal_norm < EPSILON:
            raise ValueError("Su x Sv 过于接近 0，法向量无法定义")
        normal = normal_unnormalized / normal_norm

        e1 = float(np.dot(su, su))
        f1 = float(np.dot(su, sv))
        g1 = float(np.dot(sv, sv))
        first_form = np.array([[e1, f1], [f1, g1]], dtype=float)
        det_first_form = float(np.linalg.det(first_form))
        if abs(det_first_form) < EPSILON:
            raise ValueError("第一基本形式矩阵奇异或接近奇异，无法求形状算子")

        e2 = float(np.dot(normal, suu))
        f2 = float(np.dot(normal, suv))
        g2 = float(np.dot(normal, svv))
        second_form = np.array([[e2, f2], [f2, g2]], dtype=float)

        shape_operator = np.linalg.solve(first_form, second_form)
        eigenvalues = np.linalg.eigvals(shape_operator)
        eigenvalues = np.real_if_close(eigenvalues, tol=1000)
        if np.iscomplexobj(eigenvalues):
            raise ValueError(f"主曲率出现非实数部分：{eigenvalues}")

        k_sorted = np.sort(eigenvalues.astype(float))[::-1]

        return {
            **d,
            "normal": normal,
            "normal_cross_norm": np.array(normal_norm),
            "E": np.array(e1),
            "F": np.array(f1),
            "G": np.array(g1),
            "e": np.array(e2),
            "f": np.array(f2),
            "g": np.array(g2),
            "I": first_form,
            "II": second_form,
            "shape_operator": shape_operator,
            "k1": np.array(k_sorted[0]),
            "k2": np.array(k_sorted[1]),
            "det_I": np.array(det_first_form),
        }

    def principal_curvatures(self, u: float, v: float) -> Tuple[float, float]:
        """返回主曲率 (k1, k2)，排序约定为 k1 >= k2。"""
        q = self.differential_quantities(u, v)
        return float(q["k1"]), float(q["k2"])


def load_sur(path: Union[str, Path]) -> BezierSurface:
    """读取 BezierSur.sur 这种格式的曲面文件。

    根据当前文件观察到的格式：
    第 1 行：u、v 两个方向的控制点个数
    第 2 行：u、v 两个方向的次数
    第 3 行：u 方向节点向量
    第 4 行：v 方向节点向量
    后续行：控制点 x y z w，按行优先顺序列出为 P[i,j]
    """
    path = Path(path)
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(lines) < 5:
        raise ValueError(f"{path} 数据行数不足")

    count_u, count_v = map(int, lines[0].split())
    degree_u, degree_v = map(int, lines[1].split())
    knot_u = np.array([float(x) for x in lines[2].split()], dtype=float)
    knot_v = np.array([float(x) for x in lines[3].split()], dtype=float)

    expected_knot_u = count_u + degree_u + 1
    expected_knot_v = count_v + degree_v + 1
    if len(knot_u) != expected_knot_u or len(knot_v) != expected_knot_v:
        raise ValueError(
            "节点向量长度不匹配："
            f"实际为 ({len(knot_u)}, {len(knot_v)})，"
            f"应为 ({expected_knot_u}, {expected_knot_v})。"
        )

    rows = [[float(x) for x in line.split()] for line in lines[4:]]
    expected_points = count_u * count_v
    if len(rows) != expected_points:
        raise ValueError(f"应有 {expected_points} 个控制点，实际读取到 {len(rows)} 个")
    if any(len(row) != 4 for row in rows):
        raise ValueError("每个控制点必须包含 x y z w 四个数")

    raw = np.array(rows, dtype=float).reshape(count_u, count_v, 4)
    weights = raw[:, :, 3]
    if np.any(np.abs(weights) < EPSILON):
        raise ValueError("控制点权重不能为 0")
    control_points = raw[:, :, :3]

    return BezierSurface(
        degree_u=degree_u,
        degree_v=degree_v,
        knot_u=knot_u,
        knot_v=knot_v,
        control_points=control_points,
        weights=weights,
    )


def is_clamped_bezier_knot_vector(knot: np.ndarray, degree: int) -> bool:
    """判断节点向量是否为 Bezier 曲面的夹持节点形式 [0...0, 1...1]。"""
    expected = np.array([0.0] * (degree + 1) + [1.0] * (degree + 1), dtype=float)
    return knot.shape == expected.shape and np.allclose(knot, expected)
