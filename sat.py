import threading
from manimlib import *
import numpy as np

# Print-friendly light-theme palette on a white background
# BG_COLOR = "#FFFFFF"
# TEXT_COLOR = "#000000"
# INK_DARK = "#1F2937"
# BASELINE_COLOR = "#6B7280"
# SQUARE_COLOR = "#1D4ED8"
# TRIANGLE_COLOR = "#0F766E"
# GAP_COLOR = "#B45309"

# --- Dark theme (matches the first manimgl version) ---
# BG_COLOR = "#000000"
# TEXT_COLOR = "#FFFFFF"
# INK_DARK = "#FFFFFF"
# BASELINE_COLOR = GREY_B
# SQUARE_COLOR = BLUE
# TRIANGLE_COLOR = TEAL
# GAP_COLOR = YELLOW
# BG_RGBA = [0.0, 0.0, 0.0, 1.0]
# FILL_OPACITY = 0.25
# GHOST_OPACITY = 0.65

# -- Dark 2
BG_COLOR = "#132944"
TEXT_COLOR = "#F4EFE6"        # Warm ivory (soft on navy, high contrast)
INK_DARK = "#F4EFE6"
BASELINE_COLOR = "#8FA3B8"    # Muted slate-blue
SQUARE_COLOR = "#5AA9E6"      # Crisp sky/steel blue (stands out from navy BG)
TRIANGLE_COLOR = "#38B2AC"    # Bright teal
GAP_COLOR = "#E5B85B"         # Warm gold (matches the emblem trim)
BG_RGBA = [0.0745, 0.1608, 0.2667, 1.0]
FILL_OPACITY = 0.22
GHOST_OPACITY = 0.60

def make_dashed_rect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color=SQUARE_COLOR,
    stroke_width=2.5,
    dash_len=0.14,
):
    corners = [
        np.array([x0, y0, 0.0]),
        np.array([x1, y0, 0.0]),
        np.array([x1, y1, 0.0]),
        np.array([x0, y1, 0.0]),
    ]
    edges = VGroup()
    for i in range(4):
        p_start = corners[i]
        p_end = corners[(i + 1) % 4]
        length = float(np.linalg.norm(p_end - p_start))
        n_dashes = max(2, int(length / dash_len))
        for k in range(0, n_dashes, 2):
            t0 = k / n_dashes
            t1 = min(1.0, (k + 1) / n_dashes)
            a = p_start + (p_end - p_start) * t0
            b = p_start + (p_end - p_start) * t1
            edges.add(Line(a, b, color=color, stroke_width=stroke_width))
    return edges


def make_right_angle_marker(apex, left_pt, right_pt, size=0.28, color=TRIANGLE_COLOR, stroke_width=2.5):
    """Build an 'L'-shaped right-angle corner inside the triangle at `apex`."""
    u_left = (left_pt - apex) / np.linalg.norm(left_pt - apex)
    u_right = (right_pt - apex) / np.linalg.norm(right_pt - apex)
    p1 = apex + u_left * size
    p_corner = apex + (u_left + u_right) * size
    p2 = apex + u_right * size
    marker = VMobject(color=color, stroke_width=stroke_width)
    marker.set_points_as_corners([p1, p_corner, p2])
    return marker


def make_equal_leg_tick(
    start_pt,
    end_pt,
    bar_len=0.24,
    bar_gap=0.07,
    color=TRIANGLE_COLOR,
    stroke_width=2.5,
):
    """Build a '=' tick mark centered on a triangle leg, perpendicular to the leg."""
    mid = (start_pt + end_pt) / 2.0
    leg_vec = end_pt - start_pt
    leg_dir = leg_vec / np.linalg.norm(leg_vec)
    perp_dir = np.array([-leg_dir[1], leg_dir[0], 0.0])
    group = VGroup()
    for offset in (-bar_gap / 2.0, bar_gap / 2.0):
        center = mid + leg_dir * offset
        a = center - perp_dir * (bar_len / 2.0)
        b = center + perp_dir * (bar_len / 2.0)
        group.add(Line(a, b, color=color, stroke_width=stroke_width))
    return group


class SquareApproachingTriangle(Scene):
    CONFIG = {
        "camera_config": {
            "background_color": BG_COLOR,
        }
    }

    def setup(self):
        super().setup()
        self.camera.background_rgba = BG_RGBA
        if hasattr(self.camera, "set_background_rgba"):
            self.camera.set_background_rgba(BG_RGBA)
        if hasattr(self.camera, "background_color"):
            self.camera.background_color = BG_COLOR
        self._key_event = threading.Event()
        self._waiting_for_key = False
        self._wait_keys = {32, 13, 65293}  # Space, Return, keypad Enter

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        super().on_key_press(symbol, modifiers)
        if self._waiting_for_key and symbol in self._wait_keys:
            self._key_event.set()

    def wait_for_key(self, prompt_text: str = "Press SPACE to continue"):
        self.wait(6.0)
        #prompt = Text(prompt_text, font_size=22, color=TEXT_COLOR)
        #prompt.set_color(TEXT_COLOR).set_fill(TEXT_COLOR, opacity=1)
        #prompt.to_edge(UP, buff=0.35)
        #self.add(prompt)
        #self._key_event.clear()
        #self._waiting_for_key = True
        #try:
        #    while not self._key_event.is_set():
        #        self.wait(0.05)
        #finally:
        #    self._waiting_for_key = False
        #    self.remove(prompt)

    def construct(self):
        # Mathematical dimensions (in problem units)
        square_side = 8.0
        gap = 10.0
        hypotenuse = 26.0
        triangle_height = hypotenuse / 2.0  # 13.0 for an isosceles right triangle

        # Scale so the full 44-unit span (8 + 10 + 26) fits with comfortable margin
        total_span = square_side + gap + hypotenuse
        frame_width = 14.5
        self.camera.frame.set_width(frame_width)
        scale = (frame_width * 0.86) / total_span

        s_len = square_side * scale
        g_len = gap * scale
        h_len = hypotenuse * scale
        t_h = triangle_height * scale
        baseline_y = -1.45

        # Center the initial [square | gap | triangle] layout around x = 0
        span_center_offset = -total_span * scale / 2.0
        sq_left_start = span_center_offset
        sq_right_start = sq_left_start + s_len
        tri_left_x = sq_right_start + g_len
        tri_right_x = tri_left_x + h_len
        tri_apex_x = (tri_left_x + tri_right_x) / 2.0

        p_left = np.array([tri_left_x, baseline_y, 0.0])
        p_right = np.array([tri_right_x, baseline_y, 0.0])
        p_apex = np.array([tri_apex_x, baseline_y + t_h, 0.0])

        triangle = Polygon(
            p_left,
            p_right,
            p_apex,
            color=TRIANGLE_COLOR,
            fill_color=TRIANGLE_COLOR,
            fill_opacity=0.14,
            stroke_width=3,
        )
        right_angle_marker = make_right_angle_marker(
            p_apex, p_left, p_right, size=0.30, color=TRIANGLE_COLOR, stroke_width=2.5
        )
        leg_eq_marks = VGroup(
            make_equal_leg_tick(p_apex, p_left, color=TRIANGLE_COLOR),
            make_equal_leg_tick(p_apex, p_right, color=TRIANGLE_COLOR),
        )

        # Fixed dashed ghost of the square's starting position
        start_square_ghost = make_dashed_rect(
            sq_left_start,
            baseline_y,
            sq_right_start,
            baseline_y + s_len,
            color=SQUARE_COLOR,
            stroke_width=2.2,
            dash_len=0.14,
        ).set_opacity(0.55)

        square = Polygon(
            [sq_left_start, baseline_y, 0],
            [sq_right_start, baseline_y, 0],
            [sq_right_start, baseline_y + s_len, 0],
            [sq_left_start, baseline_y + s_len, 0],
            color=SQUARE_COLOR,
            fill_color=SQUARE_COLOR,
            fill_opacity=0.14,
            stroke_width=3,
        )

        # Shared horizontal reference line (extended for entry + exit travel)
        exit_margin = (hypotenuse + square_side) * scale + 1.0
        baseline = Line(
            [sq_left_start - 1.0, baseline_y, 0],
            [tri_right_x + exit_margin, baseline_y, 0],
            color=BASELINE_COLOR,
            stroke_width=2,
        )

        sq_right_tracker = ValueTracker(sq_right_start)

        def make_gap_indicator():
            current_sq_right = sq_right_tracker.get_value()
            y = baseline_y - 0.75
            group = VGroup()
            if tri_left_x - current_sq_right > 1e-3:
                dist_units = (tri_left_x - current_sq_right) / scale
                line = Line([current_sq_right, y, 0], [tri_left_x, y, 0], color=GAP_COLOR, stroke_width=2.5)
                left_tip = ArrowTip(angle=PI).scale(0.6).set_color(GAP_COLOR).move_to([current_sq_right, y, 0])
                right_tip = ArrowTip(angle=0).scale(0.6).set_color(GAP_COLOR).move_to([tri_left_x, y, 0])
                label = Text(f"gap = {dist_units:.1f}", font_size=22, color=TEXT_COLOR)
                label.set_color(TEXT_COLOR).set_fill(TEXT_COLOR, opacity=1)
                label.move_to([(current_sq_right + tri_left_x) / 2.0, y - 0.32, 0])
                group.add(line, left_tip, right_tip, label)
            else:
                status = Text("crossing / exited", font_size=20, color=TEXT_COLOR)
                status.set_color(TEXT_COLOR).set_fill(TEXT_COLOR, opacity=1)
                status.move_to([tri_apex_x, y - 0.32, 0])
                group.add(status)
            return group

        gap_indicator = always_redraw(make_gap_indicator)

        # Labels for the shapes (explicitly force fill and stroke color to black for manimgl Text)
        sq_label = Text("Square", font_size=22, color=TEXT_COLOR)
        sq_label.set_color(TEXT_COLOR).set_fill(TEXT_COLOR, opacity=1)
        sq_label.add_updater(lambda m: m.move_to(square.get_center()))

        sq_top_label = Text("8", font_size=22, color=TEXT_COLOR)
        sq_top_label.set_color(TEXT_COLOR).set_fill(TEXT_COLOR, opacity=1)
        sq_top_label.add_updater(lambda m: m.move_to([square.get_center()[0], square.get_top()[1] + 0.25, 0]))

        tri_label = Text("Hyp = 26", font_size=22, color=TEXT_COLOR)
        tri_label.set_color(TEXT_COLOR).set_fill(TEXT_COLOR, opacity=1)
        tri_label.move_to([tri_apex_x, baseline_y - 0.35, 0])

        # Draw initial setup
        self.play(ShowCreation(baseline))
        self.add(start_square_ghost)
        self.play(
            ShowCreation(square),
            ShowCreation(triangle),
            ShowCreation(right_angle_marker),
            ShowCreation(leg_eq_marks),
        )
        self.play(FadeIn(sq_label), FadeIn(sq_top_label), FadeIn(tri_label), FadeIn(gap_indicator))
        self.wait(0.6)

        # Phase 1: approach across the 10-unit gap to touch the triangle
        for step in [3.0, 3.0, 2.0, 2.0]:
            dx = step * scale
            self.play(
                square.animate.shift(RIGHT * dx),
                sq_right_tracker.animate.increment_value(dx),
                run_time=0.75,
                rate_func=smooth,
            )
            self.wait(0.25)

        # Pause at the end of the first pass until Space or Enter is pressed
        self.wait_for_key("First pass done - press SPACE to continue")

        # Phase 2: continue into the triangle and out past its right edge, step by step
        pass_through_steps = [4, 2, 2, 4, 4, 2, 2]
        total_steps = len(pass_through_steps)
        traveled = 0
        for i, step in enumerate(pass_through_steps, start=1):
            dx = step * scale
            self.play(
                square.animate.shift(RIGHT * dx),
                sq_right_tracker.animate.increment_value(dx),
                run_time=0.75,
                rate_func=smooth,
            )
            traveled += step
            self.wait(0.25)
            if i < total_steps:
                self.wait_for_key(f"Step {i}/{total_steps} (+{step}, total {traveled}) - press SPACE")

        self.wait(1.0)


if __name__ == "__main__":
    pass
