"""ManimGL animation: an 8-unit square moving across a right triangle.

The scene illustrates an isosceles right triangle with hypotenuse 26 (height 13)
and a square of side 8 starting 10 units to its left on a shared baseline.

Run from the terminal with:
    manimgl sat.py SquareApproachingTriangle
"""

import threading

import numpy as np
from manimlib import *

# ---------------------------------------------------------------------------
# Color Themes
# ---------------------------------------------------------------------------
# Active theme: navy background with warm ivory text and cool shape accents.
BG_COLOR = "#132944"
BG_RGBA = [0.0745, 0.1608, 0.2667, 1.0]  # Normalized RGBA equivalent of #132944
TEXT_COLOR = "#F4EFE6"                   # Warm ivory (high contrast on navy)
BASELINE_COLOR = "#8FA3B8"               # Muted slate-blue
SQUARE_COLOR = "#5AA9E6"                 # Sky/steel blue
TRIANGLE_COLOR = "#38B2AC"               # Bright teal
GAP_COLOR = "#E5B85B"                    # Warm gold
CROSS_COLOR = "#EF4444"                  # Crisp red for intersection bullets

# Alternate themes (uncomment one block to switch palettes):
#
# -- Light theme (print-friendly on white) --
# BG_COLOR = "#FFFFFF"
# BG_RGBA = [1.0, 1.0, 1.0, 1.0]
# TEXT_COLOR = "#000000"
# BASELINE_COLOR = "#6B7280"
# SQUARE_COLOR = "#1D4ED8"
# TRIANGLE_COLOR = "#0F766E"
# GAP_COLOR = "#B45309"
#
# -- Classic dark theme (pure black background) --
# BG_COLOR = "#000000"
# BG_RGBA = [0.0, 0.0, 0.0, 1.0]
# TEXT_COLOR = "#FFFFFF"
# BASELINE_COLOR = GREY_B
# SQUARE_COLOR = BLUE
# TRIANGLE_COLOR = TEAL
# GAP_COLOR = YELLOW

# ---------------------------------------------------------------------------
# Style & Playback Constants
# ---------------------------------------------------------------------------
# Subtle translucent fill inside the square and triangle.
SHAPE_FILL_OPACITY = 0.14
GHOST_OPACITY = 0.55  # Opacity of the dashed starting-position outline
CROSS_RADIUS = 0.09   # Radius of each red intersection bullet

# When False, `wait_for_key` simply pauses for PAUSE_SECONDS (for rendering).
# When True, it waits for Space, Return, or keypad Enter in the window.
INTERACTIVE_PAUSE = False
PAUSE_SECONDS = 6.0
# Pyglet/X11 key symbols: Space, Return, KP_Enter
WAIT_KEY_CODES = {32, 13, 65293}


# ---------------------------------------------------------------------------
# Geometry & Text Helpers
# ---------------------------------------------------------------------------
def make_label(text: str, font_size: int = 22, color: str = TEXT_COLOR) -> Text:
    """Create a ManimGL Text mobject with explicit fill and stroke color.

    In ManimGL, setting `color=...` in the constructor alone can leave fill
    opacity or color inconsistent on some renderers, so we explicitly apply both
    `set_color` and `set_fill(..., opacity=1)`.
    """
    label = Text(text, font_size=font_size, color=color)
    label.set_color(color).set_fill(color, opacity=1)
    return label


def make_dashed_rect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color=SQUARE_COLOR,
    stroke_width: float = 2.5,
    dash_len: float = 0.14,
) -> VGroup:
    """Build an axis-aligned dashed rectangle from (x0, y0) to (x1, y1)."""
    # Corners ordered counter-clockwise so each consecutive pair forms one edge.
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
        edge_vec = p_end - p_start
        length = float(np.linalg.norm(edge_vec))

        # Split the edge into equal segments and draw every even one (dashes).
        n_segments = max(2, int(length / dash_len))
        for k in range(0, n_segments, 2):
            t0 = k / n_segments
            t1 = min(1.0, (k + 1) / n_segments)
            a = p_start + edge_vec * t0
            b = p_start + edge_vec * t1
            edges.add(Line(a, b, color=color, stroke_width=stroke_width))
    return edges


def make_right_angle_marker(
    apex: np.ndarray,
    left_pt: np.ndarray,
    right_pt: np.ndarray,
    size: float = 0.28,
    color=TRIANGLE_COLOR,
    stroke_width: float = 2.5,
) -> VMobject:
    """Build an 'L'-shaped right-angle symbol inside the triangle at `apex`."""
    # Unit vectors pointing from the apex along each of the two legs.
    u_left = (left_pt - apex) / np.linalg.norm(left_pt - apex)
    u_right = (right_pt - apex) / np.linalg.norm(right_pt - apex)

    # For perpendicular unit vectors, these points form an inner square corner.
    p1 = apex + u_left * size
    p_corner = apex + (u_left + u_right) * size
    p2 = apex + u_right * size

    marker = VMobject(color=color, stroke_width=stroke_width)
    marker.set_points_as_corners([p1, p_corner, p2])
    return marker


def make_equal_leg_tick(
    start_pt: np.ndarray,
    end_pt: np.ndarray,
    bar_len: float = 0.24,
    bar_gap: float = 0.07,
    color=TRIANGLE_COLOR,
    stroke_width: float = 2.5,
) -> VGroup:
    """Build a double-bar tick mark on a leg to denote equal side lengths."""
    mid = (start_pt + end_pt) / 2.0
    leg_vec = end_pt - start_pt
    leg_dir = leg_vec / np.linalg.norm(leg_vec)
    # Rotate `leg_dir` 90° counter-clockwise in XY to get the perpendicular.
    perp_dir = np.array([-leg_dir[1], leg_dir[0], 0.0])

    group = VGroup()
    for offset in (-bar_gap / 2.0, bar_gap / 2.0):
        center = mid + leg_dir * offset
        a = center - perp_dir * (bar_len / 2.0)
        b = center + perp_dir * (bar_len / 2.0)
        group.add(Line(a, b, color=color, stroke_width=stroke_width))
    return group


def _cross2d(u: np.ndarray, v: np.ndarray) -> float:
    """Return the 2D scalar cross product (z-component) of vectors u and v."""
    return float(u[0] * v[1] - u[1] * v[0])


def segment_intersection(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    tol: float = 1e-6,
) -> np.ndarray | None:
    """Return the intersection point of segments AB and CD, or None.

    Returns None when the segments do not meet or are parallel/collinear.
    """
    r = b - a
    s = d - c
    denom = _cross2d(r, s)
    if abs(denom) < tol:
        return None

    t = _cross2d(c - a, s) / denom
    u = _cross2d(c - a, r) / denom
    if -tol <= t <= 1.0 + tol and -tol <= u <= 1.0 + tol:
        pt = a + t * r
        return np.array([pt[0], pt[1], 0.0])
    return None


def find_cross_points(
    edges_a: list[tuple[np.ndarray, np.ndarray]],
    edges_b: list[tuple[np.ndarray, np.ndarray]],
    dedup_tol: float = 1e-3,
) -> list[np.ndarray]:
    """Find unique intersection points across two lists of 2D line segments."""
    points: list[np.ndarray] = []
    for a, b in edges_a:
        for c, d in edges_b:
            pt = segment_intersection(a, b, c, d)
            if pt is None:
                continue
            # Merge near-identical points when corners coincide with vertices.
            if not any(np.linalg.norm(pt - p) < dedup_tol for p in points):
                points.append(pt)
    return points


def make_double_arrow(
    x0: float,
    x1: float,
    y: float,
    color=GAP_COLOR,
    stroke_width: float = 2.5,
    tip_scale: float = 0.6,
) -> VGroup:
    """Build a horizontal double-headed arrow flush with endpoints x0 and x1."""
    left_tip = (
        ArrowTip(angle=PI)
        .scale(tip_scale)
        .set_color(color)
        .move_to([x0, y, 0], aligned_edge=LEFT)
    )
    right_tip = (
        ArrowTip(angle=0)
        .scale(tip_scale)
        .set_color(color)
        .move_to([x1, y, 0], aligned_edge=RIGHT)
    )

    # Scale tips down for very short live gaps so they never overlap x0/x1.
    span = x1 - x0
    tip_w = left_tip.get_width()
    if span < 2 * tip_w:
        shrink = max(0.05, span / (2 * tip_w))
        left_tip.scale(shrink, about_point=[x0, y, 0])
        right_tip.scale(shrink, about_point=[x1, y, 0])
        tip_w = left_tip.get_width()

    # Tuck shaft ends inside the arrowheads so the line never pokes past tips.
    inset = tip_w * 0.7
    group = VGroup()
    if span > 2 * inset:
        line = Line(
            [x0 + inset, y, 0],
            [x1 - inset, y, 0],
            color=color,
            stroke_width=stroke_width,
        )
        group.add(line)
    group.add(left_tip, right_tip)
    return group


def make_dimension_indicator(
    x0: float,
    x1: float,
    base_y: float,
    dim_y: float,
    text: str,
    color=BASELINE_COLOR,
) -> VGroup:
    """Build a static dimension with drop ticks, double arrow, and label."""
    ticks = VGroup(
        Line(
            [x0, base_y, 0],
            [x0, dim_y - 0.10, 0],
            color=color,
            stroke_width=1.5,
        ),
        Line(
            [x1, base_y, 0],
            [x1, dim_y - 0.10, 0],
            color=color,
            stroke_width=1.5,
        ),
    )
    arrow = make_double_arrow(x0, x1, dim_y, color=color)
    label = make_label(text)
    label.move_to([(x0 + x1) / 2.0, dim_y - 0.30, 0])
    return VGroup(ticks, arrow, label)


def make_cross_bullets(
    points: list[np.ndarray],
    color=CROSS_COLOR,
    radius: float = CROSS_RADIUS,
) -> VGroup:
    """Create solid circular bullets positioned at each intersection point."""
    bullets = VGroup()
    for pt in points:
        dot = Dot(point=pt, radius=radius, color=color)
        dot.set_fill(color, opacity=1.0)
        bullets.add(dot)
    return bullets


# ---------------------------------------------------------------------------
# Scene Definition
# ---------------------------------------------------------------------------
class SquareApproachingTriangle(Scene):
    """Animates a square crossing a gap and an isosceles right triangle."""

    CONFIG = {
        "camera_config": {
            "background_color": BG_COLOR,
        }
    }

    def setup(self) -> None:
        """Set the background color and key-wait state before `construct`."""
        super().setup()

        # ManimGL versions differ on whether the camera reads `background_rgba`,
        # `set_background_rgba()`, or `background_color`, so set all hooks.
        self.camera.background_rgba = BG_RGBA
        if hasattr(self.camera, "set_background_rgba"):
            self.camera.set_background_rgba(BG_RGBA)
        if hasattr(self.camera, "background_color"):
            self.camera.background_color = BG_COLOR

        # Used only when INTERACTIVE_PAUSE is True to wait for Space/Enter.
        self._key_event = threading.Event()
        self._waiting_for_key = False

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        """Window callback: release `wait_for_key` on a continue key press."""
        super().on_key_press(symbol, modifiers)
        if self._waiting_for_key and symbol in WAIT_KEY_CODES:
            self._key_event.set()

    def wait_for_key(
        self, prompt_text: str = "Press SPACE to continue"
    ) -> None:
        """Pause between phases for a fixed duration or until a keypress."""
        if not INTERACTIVE_PAUSE:
            self.wait(PAUSE_SECONDS)
            return

        prompt = make_label(prompt_text)
        prompt.to_edge(UP, buff=0.35)
        self.add(prompt)

        self._key_event.clear()
        self._waiting_for_key = True
        try:
            # Yield to ManimGL's event loop so window input stays responsive.
            while not self._key_event.is_set():
                self.wait(0.05)
        finally:
            self._waiting_for_key = False
            self.remove(prompt)

    def construct(self) -> None:
        # 1. Problem dimensions and movement steps (in abstract "problem units")
        square_side = 8.0
        gap = 10.0
        hypotenuse = 26.0
        # For an isosceles right triangle on its hypotenuse, h = hyp / 2.
        triangle_height = hypotenuse / 2.0  # 13.0

        phase1_steps = [4.0, 6.0]  # Closes the 10-unit gap to contact
        # 34 units past contact (full exit past the 26-unit base + 8-unit side)
        pass_through_steps = [4, 4, 4, 4, 2, 2, 6, 4, 4]

        # 2. Convert problem units to ManimGL camera-frame units
        # Origin (0, 0) is at frame center. Size the span to cover both the
        # initial [square | gap | triangle] layout (44 units) and the square's
        # final right edge (8 + 10 + 34 = 52 units), using 86% of frame width.
        initial_span = square_side + gap + hypotenuse
        total_travel = sum(phase1_steps) + sum(pass_through_steps)
        final_span = square_side + total_travel
        total_span = max(initial_span, final_span)

        frame_width = 14.5
        self.camera.frame.set_width(frame_width)
        scale = (frame_width * 0.86) / total_span

        s_len = square_side * scale
        g_len = gap * scale
        h_len = hypotenuse * scale
        t_h = triangle_height * scale
        # Shift below center to leave headroom for the tall triangle.
        baseline_y = -1.45

        # Center the full horizontal journey around x = 0 for symmetric margins.
        sq_left_start = -total_span * scale / 2.0
        sq_right_start = sq_left_start + s_len
        tri_left_x = sq_right_start + g_len
        tri_right_x = tri_left_x + h_len
        tri_apex_x = (tri_left_x + tri_right_x) / 2.0

        # 3. Static geometry: triangle, markings, baseline, and start ghost
        p_left = np.array([tri_left_x, baseline_y, 0.0])
        p_right = np.array([tri_right_x, baseline_y, 0.0])
        p_apex = np.array([tri_apex_x, baseline_y + t_h, 0.0])

        triangle = Polygon(
            p_left,
            p_right,
            p_apex,
            color=TRIANGLE_COLOR,
            fill_color=TRIANGLE_COLOR,
            fill_opacity=SHAPE_FILL_OPACITY,
            stroke_width=3,
        )
        right_angle_marker = make_right_angle_marker(
            p_apex,
            p_left,
            p_right,
            size=0.30,
            color=TRIANGLE_COLOR,
            stroke_width=2.5,
        )
        leg_eq_marks = VGroup(
            make_equal_leg_tick(p_apex, p_left, color=TRIANGLE_COLOR),
            make_equal_leg_tick(p_apex, p_right, color=TRIANGLE_COLOR),
        )

        # Dashed ghost showing where the square began before moving.
        start_square_ghost = make_dashed_rect(
            sq_left_start,
            baseline_y,
            sq_right_start,
            baseline_y + s_len,
            color=SQUARE_COLOR,
            stroke_width=2.2,
            dash_len=0.14,
        ).set_opacity(GHOST_OPACITY)

        # Ground line spanning the full journey with slight side margins.
        baseline = Line(
            [sq_left_start - 1.0, baseline_y, 0],
            [sq_left_start + total_span * scale + 1.0, baseline_y, 0],
            color=BASELINE_COLOR,
            stroke_width=2,
        )

        # 4. Moving square and reactive indicators
        square = Polygon(
            [sq_left_start, baseline_y, 0],
            [sq_right_start, baseline_y, 0],
            [sq_right_start, baseline_y + s_len, 0],
            [sq_left_start, baseline_y + s_len, 0],
            color=SQUARE_COLOR,
            fill_color=SQUARE_COLOR,
            fill_opacity=SHAPE_FILL_OPACITY,
            stroke_width=3,
        )

        # Fixed reference dimensions aligned below the baseline for the
        # square side (8), original gap (10), and triangle hypotenuse (26).
        ref_dim_y = baseline_y - 0.65
        sq_side_indicator = make_dimension_indicator(
            sq_left_start, sq_right_start, baseline_y, ref_dim_y,
            f"{square_side:g}",
        )
        orig_gap_indicator = make_dimension_indicator(
            sq_right_start, tri_left_x, baseline_y, ref_dim_y, f"{gap:g}"
        )
        hyp_indicator = make_dimension_indicator(
            tri_left_x, tri_right_x, baseline_y, ref_dim_y, f"{hypotenuse:g}"
        )

        # ValueTracker stores the animated x-coordinate of the square's right.
        sq_right_tracker = ValueTracker(sq_right_start)

        def make_gap_indicator() -> VGroup:
            """Rebuild the live gap arrow/label (or status) from tracker."""
            current_sq_right = sq_right_tracker.get_value()
            y = baseline_y - 1.45
            group = VGroup()

            # Tolerance (1e-3) avoids showing "gap = 0.0" from float rounding.
            if tri_left_x - current_sq_right > 1e-3:
                dist_units = (tri_left_x - current_sq_right) / scale
                arrow = make_double_arrow(
                    current_sq_right, tri_left_x, y, color=GAP_COLOR
                )
                label = make_label(f"gap = {dist_units:.1f}")
                label_x = (current_sq_right + tri_left_x) / 2.0
                label.move_to([label_x, y - 0.32, 0])
                group.add(arrow, label)
            else:
                status = make_label("crossing / exited", font_size=20)
                status.move_to([tri_apex_x, y - 0.32, 0])
                group.add(status)
            return group

        # `always_redraw` calls `make_gap_indicator` every frame so the arrow
        # shrinks smoothly and switches text once the square hits the triangle.
        gap_indicator = always_redraw(make_gap_indicator)

        # For fixed text, `add_updater` is lighter than `always_redraw`: it
        # repositions the existing mobject each frame to follow the square.
        sq_label = make_label("Square")
        sq_label.add_updater(lambda m: m.move_to(square.get_center()))

        # 5. Intro animations
        self.play(ShowCreation(baseline))
        self.add(start_square_ghost)
        self.play(
            ShowCreation(square),
            ShowCreation(triangle),
            ShowCreation(right_angle_marker),
            ShowCreation(leg_eq_marks),
        )
        self.play(
            FadeIn(sq_label),
            FadeIn(sq_side_indicator),
            FadeIn(orig_gap_indicator),
            FadeIn(hyp_indicator),
            FadeIn(gap_indicator),
        )
        self.wait(0.6)

        def move_square(step: float) -> None:
            """Shift the square right by `step` units and sync the tracker."""
            dx = step * scale
            self.play(
                square.animate.shift(RIGHT * dx),
                sq_right_tracker.animate.increment_value(dx),
                run_time=0.75,
                rate_func=smooth,
            )
            self.wait(0.25)

        # Triangle's slanted legs used to find cross points at each pause.
        # Add (p_left, p_right) here if you also want baseline-corner bullets.
        tri_leg_edges = [(p_left, p_apex), (p_apex, p_right)]

        def current_sq_edges() -> list[tuple[np.ndarray, np.ndarray]]:
            """Return the square's 4 edges from the tracked x-position."""
            x1 = sq_right_tracker.get_value()
            x0 = x1 - s_len
            y0 = baseline_y
            y1 = baseline_y + s_len
            bl = np.array([x0, y0, 0.0])
            br = np.array([x1, y0, 0.0])
            tr = np.array([x1, y1, 0.0])
            tl = np.array([x0, y1, 0.0])
            return [(bl, br), (br, tr), (tr, tl), (tl, bl)]

        def show_cross_bullets() -> VGroup:
            """Fade in a red bullet at each current cross point."""
            pts = find_cross_points(tri_leg_edges, current_sq_edges())
            bullets = make_cross_bullets(pts)
            if len(bullets) > 0:
                self.play(FadeIn(bullets), run_time=0.25)
            return bullets

        def clear_cross_bullets(bullets: VGroup) -> None:
            """Fade out the previous position's bullets before moving."""
            if len(bullets) > 0:
                self.play(FadeOut(bullets), run_time=0.2)

        # 6. Phase 1: close the 10-unit gap until touching the triangle
        for step in phase1_steps:
            move_square(step)

        active_bullets = show_cross_bullets()
        self.wait_for_key("First pass done - press SPACE to continue")

        # 7. Phase 2: step through and exit the triangle (26 + 8 = 34 units)
        total_steps = len(pass_through_steps)
        traveled = 0
        for i, step in enumerate(pass_through_steps, start=1):
            clear_cross_bullets(active_bullets)
            move_square(step)
            active_bullets = show_cross_bullets()
            traveled += step
            if i < total_steps:
                self.wait_for_key(
                    f"Step {i}/{total_steps} (+{step}, total {traveled})"
                    " - press SPACE"
                )

        self.wait(1.0)
