import math
import time
import cv2
import numpy as np
from effects import sample_gradient

# Çizim renginden (sıcak amber) ayrılan dengeli safir-buz mavisi prizma paleti (BGR)
PRISM_STOPS = [(165, 88, 35), (205, 152, 58), (222, 192, 118)]
PRISM_ACCENT = (225, 208, 155)


def _rot_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rot_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _build_prism_geometry(sides):
    start_angle = -math.pi / 2 if sides == 3 else math.pi / 4
    half_h = 0.78 if sides == 3 else 0.68
    verts = []
    for y in (-half_h, half_h):
        for i in range(sides):
            ang = start_angle + (2.0 * math.pi * i) / sides
            verts.append([math.cos(ang), y, math.sin(ang)])

    edges = []
    faces = [list(range(sides)), list(range(sides, 2 * sides))]
    for i in range(sides):
        nxt = (i + 1) % sides
        edges.append((i, nxt))
        edges.append((sides + i, sides + nxt))
        edges.append((i, sides + i))
        faces.append([i, nxt, sides + nxt, sides + i])

    return np.array(verts, dtype=np.float32), edges, faces


def _draw_gradient_line(img, p1, p2, stops, t_start, t_end, thickness, shade=1.0, steps=5):
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    for s in range(steps):
        u0 = s / steps
        u1 = (s + 1) / steps
        ax, ay = int(round(x1 + (x2 - x1) * u0)), int(round(y1 + (y2 - y1) * u0))
        bx, by = int(round(x1 + (x2 - x1) * u1)), int(round(y1 + (y2 - y1) * u1))
        col = sample_gradient(stops, t_start + (t_end - t_start) * (u0 + u1) * 0.5)
        shaded = (int(col[0] * shade), int(col[1] * shade), int(col[2] * shade))
        cv2.line(img, (ax, ay), (bx, by), shaded, thickness, cv2.LINE_AA)


class StirTracker:
    """İşaret parmağıyla yapılan çay karıştırma hareketini normal çizimden ayırır ve açısal hızını (rad/s) ölçer."""

    def __init__(self, detect_window=0.80, active_window=0.38):
        self.detect_window = detect_window
        self.active_window = active_window
        self.points = []
        self.smooth_x = None
        self.smooth_y = None

    def reset(self):
        self.points.clear()
        self.smooth_x = None
        self.smooth_y = None

    def feed(self, x, y, now=None, active=False):
        if now is None:
            now = time.perf_counter()

        if self.smooth_x is None:
            self.smooth_x, self.smooth_y = float(x), float(y)
            self.points.append((now, self.smooth_x, self.smooth_y))
            return False, 0.0, now

        self.smooth_x = 0.50 * x + 0.50 * self.smooth_x
        self.smooth_y = 0.50 * y + 0.50 * self.smooth_y

        last_t, last_x, last_y = self.points[-1]
        if math.hypot(self.smooth_x - last_x, self.smooth_y - last_y) >= 3.0:
            self.points.append((now, self.smooth_x, self.smooth_y))

        self.points = [p for p in self.points if now - p[0] <= self.detect_window]

        if (now - self.points[-1][0]) > 0.14:
            return False, 0.0, now

        win = self.active_window if active else self.detect_window
        sub = [p for p in self.points if now - p[0] <= win]
        if len(sub) < (5 if active else 8):
            return False, 0.0, now

        dt_total = sub[-1][0] - sub[0][0]
        if dt_total < (0.08 if active else 0.18):
            return False, 0.0, now

        xs = np.array([p[1] for p in sub], dtype=np.float32)
        ys = np.array([p[2] for p in sub], dtype=np.float32)
        mx, my = float(xs.mean()), float(ys.mean())
        radii = np.hypot(xs - mx, ys - my)
        avg_r = float(radii.mean())

        if avg_r < 9.0 or avg_r > 155.0:
            return False, 0.0, now

        angles = np.arctan2(ys - my, xs - mx)
        deltas = np.diff(angles)
        deltas = (deltas + math.pi) % (2.0 * math.pi) - math.pi

        if float(np.abs(deltas).max()) > 1.8:
            return False, 0.0, now

        total_angle = float(deltas.sum())
        total_abs = float(np.abs(deltas).sum())
        if total_abs < 1e-5:
            return False, 0.0, now

        aligned = float(np.abs(deltas[deltas * total_angle > 0]).sum()) / total_abs
        omega = float(np.clip(total_angle / dt_total, -15.0, 15.0))

        if active:
            if aligned >= 0.55 and abs(total_angle) >= 0.35:
                return True, omega, sub[0][0]
            return False, 0.0, now

        if aligned >= 0.72 and abs(total_angle) >= 3.85 and abs(omega) >= 2.8:
            return True, omega, sub[0][0]

        return False, 0.0, now


class Prism3D:
    def __init__(self, cx, cy, radius, sides, roll=0.0):
        self.cx = float(cx)
        self.cy = float(cy)
        self.radius = float(radius)
        self.sides = sides
        self.pitch = -0.38
        self.yaw = 0.55
        self.roll = float(roll)
        self.verts, self.edges, self.faces = _build_prism_geometry(sides)
        self.spin_speed = 0.0
        self.spark_carry = 0.0

    def set_spin_speed(self, omega):
        self.spin_speed = 0.45 * omega + 0.55 * self.spin_speed

    def step_physics(self, dt, actively_stirred=False):
        if abs(self.spin_speed) > 1e-4:
            self.yaw = (self.yaw - self.spin_speed * dt) % (2.0 * math.pi)

        if not actively_stirred and abs(self.spin_speed) > 1e-4:
            # Karıştırma durduğunda sürtünmeyle doğal şekilde yavaşlayıp tamamen durur
            self.spin_speed *= math.exp(-0.85 * dt)
            linear_drop = 0.35 * dt
            if abs(self.spin_speed) <= linear_drop:
                self.spin_speed = 0.0
            else:
                self.spin_speed -= math.copysign(linear_drop, self.spin_speed)

    def project(self, focal=420.0):
        # Önce kendi ekseninde döner (yaw), sonra bakış açısı (pitch) ve bilek eğimi (roll) uygulanır
        rot = _rot_z(self.roll) @ _rot_x(self.pitch) @ _rot_y(self.yaw)
        rotated = (self.verts * self.radius) @ rot.T
        z = rotated[:, 2]
        persp = focal / np.maximum(focal - z, 80.0)
        xs = np.rint(self.cx + rotated[:, 0] * persp).astype(np.int32)
        ys = np.rint(self.cy + rotated[:, 1] * persp).astype(np.int32)
        return np.column_stack((xs, ys)), z

    def sorted_edges(self, z):
        z_max = max(self.radius * 1.25, 1.0)
        items = []
        for idx, (i, j) in enumerate(self.edges):
            avg_z = 0.5 * (float(z[i]) + float(z[j]))
            depth_t = float(np.clip((avg_z + z_max) / (2.0 * z_max), 0.0, 1.0))
            items.append((avg_z, depth_t, idx, i, j))
        items.sort(key=lambda item: item[0])
        return items

    def emit_portal_sparks(self, sparks, dt, focal=420.0):
        speed = abs(self.spin_speed)
        if speed < 0.45:
            self.spark_carry = 0.0
            return

        self.spark_carry += min(speed, 13.0) * 18.0 * dt
        count = int(self.spark_carry)
        if count <= 0:
            return
        self.spark_carry -= count

        ry = _rot_y(self.yaw)
        cam_rot = _rot_z(self.roll) @ _rot_x(self.pitch)

        for _ in range(min(count, 6)):
            i, j = self.edges[int(np.random.randint(0, len(self.edges)))]
            u = float(np.random.rand())
            local_p = (self.verts[i] + u * (self.verts[j] - self.verts[i])) * self.radius

            p_yaw = local_p @ ry.T
            tangential = np.array(
                [-p_yaw[2] * self.spin_speed, 0.0, p_yaw[0] * self.spin_speed],
                dtype=np.float32,
            )
            radial = np.array([p_yaw[0], 0.0, p_yaw[2]], dtype=np.float32) * (0.42 * speed)
            jitter = np.random.uniform(-28.0, 28.0, size=3).astype(np.float32)
            vel_yaw = tangential * 0.85 + radial + jitter

            p_cam = p_yaw @ cam_rot.T
            v_cam = vel_yaw @ cam_rot.T
            persp = focal / max(focal - float(p_cam[2]), 80.0)

            sx = self.cx + float(p_cam[0]) * persp
            sy = self.cy + float(p_cam[1]) * persp
            svx = float(v_cam[0]) * persp
            svy = float(v_cam[1]) * persp - float(np.random.uniform(10.0, 35.0))
            sparks.spawn(sx, sy, svx, svy, life_range=(0.24, 0.48))

    def render(self, frame, thickness, phase=0.0):
        pts, z = self.project()

        face_overlay = frame.copy()
        face_items = sorted(
            [(sum(float(z[v]) for v in f) / len(f), f) for f in self.faces],
            key=lambda item: item[0],
        )
        z_max = max(self.radius * 1.25, 1.0)
        for avg_z, f in face_items:
            depth_t = float(np.clip((avg_z + z_max) / (2.0 * z_max), 0.0, 1.0))
            f_col = sample_gradient(PRISM_STOPS, phase + depth_t * 0.45)
            cv2.fillPoly(face_overlay, [pts[f].reshape((-1, 1, 2))], f_col, cv2.LINE_AA)
        cv2.addWeighted(face_overlay, 0.08, frame, 0.92, 0, frame)

        n_edges = len(self.edges)
        for _, depth_t, idx, i, j in self.sorted_edges(z):
            t0 = phase + idx / n_edges
            shade = 0.44 + 0.52 * depth_t
            edge_t = max(2, int(round(thickness * (0.52 + 0.40 * depth_t))))
            _draw_gradient_line(frame, pts[i], pts[j], PRISM_STOPS, t0, t0 + 0.30, edge_t, shade=shade, steps=5)

        for idx, (px, py) in enumerate(pts):
            if z[idx] > 0:
                cv2.circle(frame, (int(px), int(py)), 2, PRISM_ACCENT, cv2.FILLED, cv2.LINE_AA)

        return frame

    def bake(self, canvas, alpha_mask, thickness, phase=0.0):
        pts, z = self.project()
        n_edges = len(self.edges)
        for _, depth_t, idx, i, j in self.sorted_edges(z):
            alpha_val = int(round(255 * (0.58 + 0.42 * depth_t)))
            edge_t = max(2, int(round(thickness * (0.52 + 0.40 * depth_t))))
            t0 = phase + idx / n_edges
            _draw_gradient_line(canvas, pts[i], pts[j], PRISM_STOPS, t0, t0 + 0.30, edge_t, shade=alpha_val / 255.0, steps=5)
            cv2.line(
                alpha_mask,
                (int(pts[i][0]), int(pts[i][1])),
                (int(pts[j][0]), int(pts[j][1])),
                alpha_val,
                edge_t,
                cv2.LINE_AA,
            )


class ShapeDrawer:
    def __init__(
        self,
        enter_frames=4,
        exit_grace_frames=4,
        hold_duration=0.65,
        steady_px=10.0,
        steady_r=5.0,
        steady_roll=0.10,
    ):
        self.enter_frames = enter_frames
        self.exit_grace_frames = exit_grace_frames
        self.hold_duration = hold_duration
        self.steady_px = steady_px
        self.steady_r = steady_r
        self.steady_roll = steady_roll

        self.prisms = []
        self.candidate_sides = None
        self.enter_streak = 0
        self.missing_streak = 0
        self.active_sides = None
        self.locked = False

        self.smooth_cx = 0.0
        self.smooth_cy = 0.0
        self.smooth_r = 40.0
        self.smooth_roll = 0.0
        self.anchor_x = 0.0
        self.anchor_y = 0.0
        self.anchor_r = 40.0
        self.anchor_roll = 0.0
        self.last_update_time = time.perf_counter()

        self.preview_prism = None
        self.progress = 0.0

        self.flash_prism = None
        self.flash_start = 0.0
        self.flash_duration = 0.24

    def has_prisms(self):
        return len(self.prisms) > 0

    def release(self):
        self.candidate_sides = None
        self.enter_streak = 0
        self.missing_streak = 0
        self.active_sides = None
        self.locked = False
        self.preview_prism = None
        self.progress = 0.0

    def tick_missing(self):
        if self.candidate_sides is None:
            return
        self.missing_streak += 1
        if self.missing_streak >= self.exit_grace_frames:
            self.release()

    def apply_global_spin(self, omega):
        for prism in self.prisms:
            prism.set_spin_speed(omega)

    def step_physics(self, dt, sparks=None, actively_stirred=False):
        for prism in self.prisms:
            prism.step_physics(dt, actively_stirred=actively_stirred)
            if sparks is not None:
                prism.emit_portal_sparks(sparks, dt)

    def bake_all_to_canvas(self, canvas, alpha_mask, thickness, phase=0.0):
        for prism in self.prisms:
            prism.bake(canvas, alpha_mask, thickness, phase=phase)
        self.prisms.clear()
        self.flash_prism = None

    def update_placement(self, sides, cx, cy, finger_span, hand_tilt=0.0):
        self.missing_streak = 0
        now = time.perf_counter()
        dt = min(now - self.last_update_time, 0.08)
        self.last_update_time = now

        if sides != self.candidate_sides:
            self.candidate_sides = sides
            self.enter_streak = 1
            self.active_sides = None
            self.locked = False
            self.preview_prism = None
            self.progress = 0.0
            return

        self.enter_streak += 1
        if self.enter_streak < self.enter_frames:
            return

        if self.locked:
            self.preview_prism = None
            return

        target_r = float(np.clip(finger_span * 0.38, 24.0, 76.0))
        # El neredeyse dikse sıfır eğime oturt, eğildiğinde ±65° aralığında serbestçe takip et
        target_roll = 0.0 if abs(hand_tilt) < 0.09 else float(np.clip(hand_tilt, -1.15, 1.15))

        if self.active_sides != sides:
            self.active_sides = sides
            self.smooth_cx = float(cx)
            self.smooth_cy = float(cy)
            self.smooth_r = target_r
            self.smooth_roll = target_roll
            self.anchor_x = float(cx)
            self.anchor_y = float(cy)
            self.anchor_r = target_r
            self.anchor_roll = target_roll
            self.progress = 0.0
        else:
            if math.hypot(cx - self.smooth_cx, cy - self.smooth_cy) > 2.0:
                self.smooth_cx = 0.18 * cx + 0.82 * self.smooth_cx
                self.smooth_cy = 0.18 * cy + 0.82 * self.smooth_cy
            if abs(target_r - self.smooth_r) > 1.5:
                self.smooth_r = 0.14 * target_r + 0.86 * self.smooth_r
            if abs(target_roll - self.smooth_roll) > 0.02:
                self.smooth_roll = 0.22 * target_roll + 0.78 * self.smooth_roll

        moved = math.hypot(self.smooth_cx - self.anchor_x, self.smooth_cy - self.anchor_y) > self.steady_px
        resized = abs(self.smooth_r - self.anchor_r) > self.steady_r
        tilted = abs(self.smooth_roll - self.anchor_roll) > self.steady_roll

        if moved or resized or tilted:
            self.anchor_x = self.smooth_cx
            self.anchor_y = self.smooth_cy
            self.anchor_r = self.smooth_r
            self.anchor_roll = self.smooth_roll
            self.progress = max(0.0, self.progress - dt * 2.2)
        else:
            self.progress = min(1.0, self.progress + dt / self.hold_duration)

        self.preview_prism = Prism3D(self.smooth_cx, self.smooth_cy, self.smooth_r, sides, roll=self.smooth_roll)

        if self.progress >= 1.0:
            new_prism = Prism3D(self.smooth_cx, self.smooth_cy, self.smooth_r, sides, roll=self.smooth_roll)
            self.prisms.append(new_prism)
            self.flash_prism = new_prism
            self.flash_start = now
            self.locked = True
            self.preview_prism = None
            self.progress = 0.0

    def render_overlay(self, frame, thickness, phase=0.0):
        for prism in self.prisms:
            frame = prism.render(frame, thickness, phase=phase)

        if self.preview_prism is not None:
            pts, z = self.preview_prism.project()
            guide = frame.copy()
            for _, _, idx, i, j in self.preview_prism.sorted_edges(z):
                col = sample_gradient(PRISM_STOPS, phase + idx / len(self.preview_prism.edges))
                cv2.line(guide, (int(pts[i][0]), int(pts[i][1])), (int(pts[j][0]), int(pts[j][1])), col, 2, cv2.LINE_AA)

            cx_i, cy_i = int(round(self.smooth_cx)), int(round(self.smooth_cy))
            cv2.line(guide, (cx_i - 6, cy_i), (cx_i + 6, cy_i), PRISM_ACCENT, 1, cv2.LINE_AA)
            cv2.line(guide, (cx_i, cy_i - 6), (cx_i, cy_i + 6), PRISM_ACCENT, 1, cv2.LINE_AA)
            cv2.addWeighted(guide, 0.40, frame, 0.60, 0, frame)

            if self.progress > 0.02:
                edges = self.preview_prism.edges
                total_seg = self.progress * len(edges)
                for idx, (i, j) in enumerate(edges):
                    seg_p = min(1.0, max(0.0, total_seg - idx))
                    if seg_p <= 0.0:
                        break
                    p1, p2 = pts[i], pts[j]
                    ex = int(round(p1[0] + (p2[0] - p1[0]) * seg_p))
                    ey = int(round(p1[1] + (p2[1] - p1[1]) * seg_p))
                    cv2.line(frame, (int(p1[0]), int(p1[1])), (ex, ey), PRISM_ACCENT, max(2, thickness - 1), cv2.LINE_AA)

        if self.flash_prism is not None:
            elapsed = time.perf_counter() - self.flash_start
            if elapsed >= self.flash_duration:
                self.flash_prism = None
            else:
                intensity = (1.0 - (elapsed / self.flash_duration)) * 0.65
                pts, _ = self.flash_prism.project()
                flash_layer = np.zeros_like(frame)
                for i, j in self.flash_prism.edges:
                    cv2.line(
                        flash_layer,
                        (int(pts[i][0]), int(pts[i][1])),
                        (int(pts[j][0]), int(pts[j][1])),
                        PRISM_ACCENT,
                        thickness + 2,
                        cv2.LINE_AA,
                    )
                flash_layer = cv2.GaussianBlur(flash_layer, (7, 7), 0)
                flash_layer = (flash_layer.astype(np.float32) * intensity).astype(np.uint8)
                frame = cv2.add(frame, flash_layer)

        return frame