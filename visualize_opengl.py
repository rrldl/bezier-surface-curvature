"""第三阶段：用 OpenGL 显示 Bezier 曲面和 k1/k2 曲率颜色。

操作方式：
左键拖动：旋转曲面
滚轮：缩放
方向键：移动当前选定的 (u,v) 参数点
1：显示 k1 曲率颜色
2：显示 k2 曲率颜色
C：在 k1/k2 曲率颜色之间切换
PageUp/PageDown：加快或减慢参数点移动步长
Home：选定点回到 (0.5, 0.5)
R：重置观察角度和缩放
Esc 或 Q：关闭窗口
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import glm
import moderngl
import moderngl_window
import numpy as np
from moderngl_window.text.bitmapped import TextWriter2D

from bezier_surface import EPSILON, load_sur


VERTEX_SHADER = """
#version 330

in vec3 in_position;
in vec3 in_normal;
in vec3 in_color;

uniform mat4 m_model;
uniform mat4 m_mvp;
uniform vec3 light_dir;
uniform int use_constant_color;
uniform vec3 constant_color;

out vec3 v_color;

void main() {
    vec3 normal = normalize(mat3(m_model) * in_normal);
    float light = 0.35 + 0.65 * abs(dot(normal, normalize(light_dir)));
    vec3 base_color = use_constant_color == 1 ? constant_color : in_color;
    v_color = base_color * light;
    gl_Position = m_mvp * vec4(in_position, 1.0);
}
"""


FRAGMENT_SHADER = """
#version 330

in vec3 v_color;
out vec4 frag_color;

void main() {
    frag_color = vec4(v_color, 1.0);
}
"""


MARKER_VERTEX_SHADER = """
#version 330

in vec3 in_position;

uniform mat4 m_mvp;

void main() {
    gl_Position = m_mvp * vec4(in_position, 1.0);
}
"""


MARKER_FRAGMENT_SHADER = """
#version 330

uniform vec3 marker_color;
out vec4 frag_color;

void main() {
    frag_color = vec4(marker_color, 1.0);
}
"""


def clamp(value: float, low: float, high: float) -> float:
    """把数值限制在指定范围内。"""
    return max(low, min(high, value))


def mix_color(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """线性插值两个 RGB 颜色。"""
    return a * (1.0 - t) + b * t


def curvature_to_color(k1: float, limit: float) -> np.ndarray:
    """把带符号曲率值映射成颜色。

    蓝色表示曲率为负，红色表示曲率为正，接近白色表示曲率接近 0。
    颜色越饱和，表示曲率绝对值相对越大。
    """
    neutral = np.array([0.94, 0.96, 0.92], dtype=np.float32)
    blue = np.array([0.08, 0.27, 0.85], dtype=np.float32)
    red = np.array([0.90, 0.12, 0.08], dtype=np.float32)
    t = clamp(k1 / limit, -1.0, 1.0)
    if t < 0.0:
        return mix_color(neutral, blue, -t)
    return mix_color(neutral, red, t)


def robust_color_limit(values: np.ndarray) -> float:
    """用 95% 分位数确定颜色范围，避免个别极端点压扁整体颜色。"""
    limit = float(np.percentile(np.abs(values), 95))
    if limit < EPSILON:
        return 1.0
    return limit


def make_curvature_colors(values: np.ndarray, limit: float) -> np.ndarray:
    """为一组曲率值生成 RGB 颜色数组。"""
    return np.vstack([curvature_to_color(float(value), limit) for value in values]).astype("f4")


def build_indices(samples: int) -> Tuple[np.ndarray, np.ndarray]:
    """生成三角面索引和网格线索引。"""
    triangles: List[int] = []
    lines: List[int] = []

    for i in range(samples - 1):
        for j in range(samples - 1):
            a = i * samples + j
            b = (i + 1) * samples + j
            c = i * samples + (j + 1)
            d = (i + 1) * samples + (j + 1)
            triangles.extend([a, b, c, b, d, c])

    for i in range(samples):
        for j in range(samples - 1):
            a = i * samples + j
            b = i * samples + (j + 1)
            lines.extend([a, b])

    for j in range(samples):
        for i in range(samples - 1):
            a = i * samples + j
            b = (i + 1) * samples + j
            lines.extend([a, b])

    return (
        np.array(triangles, dtype=np.uint32),
        np.array(lines, dtype=np.uint32),
    )


def sample_surface(
    surface, samples: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """均匀采样曲面，返回顶点数据、索引、归一化参数和 k1/k2 数组。

    顶点数据格式为 position(3) + normal(3) + color(3)。
    position 会做中心化和尺度归一化，便于 OpenGL 观察；默认颜色使用 k1。
    """
    points: List[np.ndarray] = []
    normals: List[np.ndarray] = []
    k1_values: List[float] = []
    k2_values: List[float] = []

    for i, u in enumerate(np.linspace(0.0, 1.0, samples)):
        for j, v in enumerate(np.linspace(0.0, 1.0, samples)):
            try:
                q = surface.differential_quantities(float(u), float(v))
            except Exception as exc:  # noqa: BLE001 - 采样阶段要报告具体退化点
                raise RuntimeError(
                    f"曲面采样失败：i={i}, j={j}, u={u:.6f}, v={v:.6f}, 原因：{exc}"
                ) from exc
            points.append(np.asarray(q["S"], dtype=np.float32))
            normals.append(np.asarray(q["normal"], dtype=np.float32))
            k1_values.append(float(q["k1"]))
            k2_values.append(float(q["k2"]))

    point_array = np.vstack(points).astype(np.float32)
    normal_array = np.vstack(normals).astype(np.float32)
    k1_array = np.asarray(k1_values, dtype=np.float32)
    k2_array = np.asarray(k2_values, dtype=np.float32)

    center = point_array.mean(axis=0)
    radius = float(np.max(np.linalg.norm(point_array - center, axis=1)))
    if radius < EPSILON:
        raise RuntimeError("曲面范围过小，无法归一化显示")
    normalized_points = (point_array - center) / radius

    colors = make_curvature_colors(k1_array, robust_color_limit(k1_array))

    vertices = np.hstack([normalized_points, normal_array, colors]).astype("f4")
    triangle_indices, line_indices = build_indices(samples)
    return vertices, triangle_indices, line_indices, center.astype(np.float32), radius, k1_array, k2_array


class BezierCurvatureViewer(moderngl_window.WindowConfig):
    """OpenGL 窗口配置类。"""

    gl_version = (3, 3)
    title = "Bezier Surface k1 Curvature"
    window_size = (1280, 800)
    aspect_ratio = None
    resizable = True
    samples = 4
    clear_color = (0.06, 0.07, 0.08, 1.0)

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument(
            "--file",
            default="BezierSur.sur",
            help="输入 .sur 文件路径，默认 BezierSur.sur",
        )
        parser.add_argument(
            "--grid-samples",
            type=int,
            default=64,
            help="每个参数方向的采样数量，默认 64",
        )

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        args = self.argv
        self.surface = load_sur(Path(args.file))
        self.sample_count = max(4, int(args.grid_samples))

        (
            self.vertices,
            self.triangle_indices,
            self.line_indices,
            self.surface_center,
            self.surface_radius,
            self.k1_values,
            self.k2_values,
        ) = sample_surface(self.surface, self.sample_count)
        self.curvature_mode = "k1"
        self.color_limits = {
            "k1": robust_color_limit(self.k1_values),
            "k2": robust_color_limit(self.k2_values),
        }

        self.program = self.ctx.program(
            vertex_shader=VERTEX_SHADER,
            fragment_shader=FRAGMENT_SHADER,
        )
        self.marker_program = self.ctx.program(
            vertex_shader=MARKER_VERTEX_SHADER,
            fragment_shader=MARKER_FRAGMENT_SHADER,
        )

        self.vbo = self.ctx.buffer(self.vertices.tobytes())
        self.triangle_ibo = self.ctx.buffer(self.triangle_indices.tobytes())
        self.line_ibo = self.ctx.buffer(self.line_indices.tobytes())
        self.vao_surface = self.ctx.vertex_array(
            self.program,
            [(self.vbo, "3f 3f 3f", "in_position", "in_normal", "in_color")],
            self.triangle_ibo,
        )
        self.vao_lines = self.ctx.vertex_array(
            self.program,
            [(self.vbo, "3f 3f 3f", "in_position", "in_normal", "in_color")],
            self.line_ibo,
        )

        self.marker_vbo = self.ctx.buffer(reserve=6 * 3 * 4)
        self.marker_vao = self.ctx.vertex_array(
            self.marker_program,
            [(self.marker_vbo, "3f", "in_position")],
        )

        self.text = TextWriter2D()
        self.overlay_text = ""

        self.rotation_x = -30.0
        self.rotation_y = 35.0
        self.zoom = 2.7
        self.selected_u = 0.5
        self.selected_v = 0.5
        self.uv_step = 0.02
        self.selected_k1 = 0.0
        self.selected_k2 = 0.0

        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.update_selected_point()

    def normalized_position(self, point: np.ndarray) -> np.ndarray:
        """把曲面原始坐标转换成显示用的归一化坐标。"""
        return (np.asarray(point, dtype=np.float32) - self.surface_center) / self.surface_radius

    def update_selected_point(self) -> None:
        """更新当前选定参数点的曲率数值和曲面标记位置。"""
        q = self.surface.differential_quantities(self.selected_u, self.selected_v)
        self.selected_k1 = float(q["k1"])
        self.selected_k2 = float(q["k2"])
        p = self.normalized_position(q["S"])

        marker_size = 0.055
        marker_vertices = np.array(
            [
                p + np.array([-marker_size, 0.0, 0.0], dtype=np.float32),
                p + np.array([marker_size, 0.0, 0.0], dtype=np.float32),
                p + np.array([0.0, -marker_size, 0.0], dtype=np.float32),
                p + np.array([0.0, marker_size, 0.0], dtype=np.float32),
                p + np.array([0.0, 0.0, -marker_size], dtype=np.float32),
                p + np.array([0.0, 0.0, marker_size], dtype=np.float32),
            ],
            dtype="f4",
        )
        self.marker_vbo.write(marker_vertices.tobytes())

        self.overlay_text = (
            f"mode={self.curvature_mode} | "
            f"selected u={self.selected_u:.3f}, v={self.selected_v:.3f} | "
            f"k1={self.selected_k1:.6g}, k2={self.selected_k2:.6g} | "
            f"{self.curvature_mode} color: blue negative, white near 0, red positive | "
            f"1:k1 2:k2 C:toggle | step={self.uv_step:.3f}"
        )
        self.text.text = self.overlay_text
        self.wnd.title = (
            f"Bezier Surface {self.curvature_mode} Curvature | "
            f"u={self.selected_u:.3f}, v={self.selected_v:.3f}, "
            f"k1={self.selected_k1:.6g}, k2={self.selected_k2:.6g}"
        )

    def set_curvature_mode(self, mode: str) -> None:
        """切换当前用颜色显示的曲率类型。"""
        if mode not in ("k1", "k2"):
            raise ValueError("曲率显示模式只能是 k1 或 k2")
        if mode == self.curvature_mode:
            return

        self.curvature_mode = mode
        values = self.k1_values if mode == "k1" else self.k2_values
        self.vertices[:, 6:9] = make_curvature_colors(values, self.color_limits[mode])
        self.vbo.write(self.vertices.tobytes())
        self.update_selected_point()

    def handle_mode_key(self, value) -> bool:
        """处理 k1/k2 显示模式切换按键，返回是否已处理。"""
        def key_matches(*candidates) -> bool:
            return any(candidate != "undefined" and value == candidate for candidate in candidates)

        if value == "1" or key_matches(self.wnd.keys.NUMBER_1, self.wnd.keys.NUMPAD_1):
            self.set_curvature_mode("k1")
            return True
        if value == "2" or key_matches(self.wnd.keys.NUMBER_2, self.wnd.keys.NUMPAD_2):
            self.set_curvature_mode("k2")
            return True
        if value in ("c", "C") or key_matches(self.wnd.keys.C):
            next_mode = "k2" if self.curvature_mode == "k1" else "k1"
            self.set_curvature_mode(next_mode)
            return True
        return False

    def on_unicode_char_entered(self, char: str) -> None:
        self.handle_mode_key(char)

    def mvp_matrices(self) -> Tuple[glm.mat4, glm.mat4]:
        """根据当前观察参数生成模型矩阵和 MVP 矩阵。"""
        aspect = max(self.wnd.viewport_width / max(self.wnd.viewport_height, 1), 0.1)
        projection = glm.perspective(glm.radians(45.0), aspect, 0.05, 100.0)
        view = glm.lookAt(glm.vec3(0.0, 0.0, self.zoom), glm.vec3(0.0), glm.vec3(0.0, 1.0, 0.0))
        model = glm.mat4(1.0)
        model = glm.rotate(model, glm.radians(self.rotation_x), glm.vec3(1.0, 0.0, 0.0))
        model = glm.rotate(model, glm.radians(self.rotation_y), glm.vec3(0.0, 1.0, 0.0))
        return model, projection * view * model

    def on_render(self, time: float, frametime: float) -> None:
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.viewport = self.wnd.viewport

        model, mvp = self.mvp_matrices()
        self.program["m_model"].write(model)
        self.program["m_mvp"].write(mvp)
        self.program["light_dir"].value = (0.45, 0.70, 0.55)

        self.program["use_constant_color"].value = 0
        self.vao_surface.render(mode=moderngl.TRIANGLES)

        self.program["use_constant_color"].value = 1
        self.program["constant_color"].value = (0.06, 0.07, 0.08)
        self.vao_lines.render(mode=moderngl.LINES)

        self.marker_program["m_mvp"].write(mvp)
        self.marker_program["marker_color"].value = (1.0, 0.92, 0.18)
        self.marker_vao.render(mode=moderngl.LINES, vertices=6)

        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.text.draw((16.0, float(self.wnd.viewport_height - 28)), size=18.0)
        self.ctx.disable(moderngl.BLEND)

    def on_mouse_drag_event(self, x: int, y: int, dx: int, dy: int) -> None:
        self.rotation_y += dx * 0.35
        self.rotation_x += dy * 0.35
        self.rotation_x = clamp(self.rotation_x, -89.0, 89.0)

    def on_mouse_scroll_event(self, x_offset: float, y_offset: float) -> None:
        self.zoom *= 0.90 ** y_offset
        self.zoom = clamp(self.zoom, 1.15, 10.0)

    def on_key_event(self, key, action, modifiers) -> None:
        if action != self.wnd.keys.ACTION_PRESS:
            return

        if self.handle_mode_key(key):
            return

        changed_uv = False
        if key == self.wnd.keys.LEFT:
            self.selected_u = clamp(self.selected_u - self.uv_step, 0.0, 1.0)
            changed_uv = True
        elif key == self.wnd.keys.RIGHT:
            self.selected_u = clamp(self.selected_u + self.uv_step, 0.0, 1.0)
            changed_uv = True
        elif key == self.wnd.keys.DOWN:
            self.selected_v = clamp(self.selected_v - self.uv_step, 0.0, 1.0)
            changed_uv = True
        elif key == self.wnd.keys.UP:
            self.selected_v = clamp(self.selected_v + self.uv_step, 0.0, 1.0)
            changed_uv = True
        elif key == self.wnd.keys.HOME:
            self.selected_u = 0.5
            self.selected_v = 0.5
            changed_uv = True
        elif key == self.wnd.keys.PAGE_UP:
            self.uv_step = clamp(self.uv_step * 2.0, 0.001, 0.2)
            changed_uv = True
        elif key == self.wnd.keys.PAGE_DOWN:
            self.uv_step = clamp(self.uv_step * 0.5, 0.001, 0.2)
            changed_uv = True
        elif key == self.wnd.keys.R:
            self.rotation_x = -30.0
            self.rotation_y = 35.0
            self.zoom = 2.7
        elif key in (self.wnd.keys.ESCAPE, self.wnd.keys.Q):
            self.wnd.close()

        if changed_uv:
            self.update_selected_point()


if __name__ == "__main__":
    moderngl_window.run_window_config(BezierCurvatureViewer)
