import math
import time
import cv2
import numpy as np


def sample_gradient(stops, t):
    u = 1.0 - abs(2.0 * (t % 1.0) - 1.0)
    scaled = u * (len(stops) - 1)
    idx = min(int(scaled), len(stops) - 2)
    frac = scaled - idx
    c1, c2 = stops[idx], stops[idx + 1]
    return (
        int(c1[0] + (c2[0] - c1[0]) * frac),
        int(c1[1] + (c2[1] - c1[1]) * frac),
        int(c1[2] + (c2[2] - c1[2]) * frac),
    )


class PortalSparkSystem:
    """Dönen prizmaların çevresinde orta mesafede süzülen ince buz kristali kıvılcımları."""

    def __init__(self, max_count=260):
        self.max_count = max_count
        self.sparks = []
        self.last_time = time.perf_counter()

    def spawn(self, x, y, vx, vy, life_range=(0.24, 0.48)):
        now = time.perf_counter()
        life = float(np.random.uniform(life_range[0], life_range[1]))
        is_crystal = bool(np.random.rand() < 0.35)
        self.sparks.append([float(x), float(y), float(vx), float(vy), now, life, is_crystal])
        if len(self.sparks) > self.max_count:
            self.sparks = self.sparks[-self.max_count:]

    def clear(self):
        self.sparks.clear()

    def update_and_render(self, frame):
        now = time.perf_counter()
        dt = min(now - self.last_time, 0.05)
        self.last_time = now

        if not self.sparks:
            return frame

        h, w = frame.shape[:2]
        layer = np.zeros_like(frame)
        alpha_mask = np.zeros((h, w), dtype=np.uint8)
        alive = []
        drag = max(0.0, 1.0 - 1.85 * dt)

        for s in self.sparks:
            age = now - s[4]
            if age >= s[5]:
                continue

            s[2] *= drag
            s[3] = (s[3] + 175.0 * dt) * drag
            s[0] += s[2] * dt
            s[1] += s[3] * dt

            x, y = s[0], s[1]
            if x < -15 or x >= w + 15 or y < -15 or y >= h + 15:
                continue

            rem = 1.0 - (age / s[5])

            # Canlı buz mavisi -> derin safir (kırmızı kanal düşük tutulduğu için beyaza patlamaz)
            if rem > 0.50:
                k = (rem - 0.50) / 0.50
                head_col = (255, int(205 + 28 * k), int(95 + 35 * k))
            else:
                k = rem / 0.50
                head_col = (int(205 + 50 * k), int(125 + 80 * k), int(45 + 50 * k))
            tail_col = (210, 138, 50)

            # İnce (1 px) ama gözle net okunan 10-22 px kıvılcım izi
            tail_dt = 0.036 + 0.022 * rem
            mx = int(round(x - s[2] * tail_dt * 0.45))
            my = int(round(y - s[3] * tail_dt * 0.45))
            tx = int(round(x - s[2] * tail_dt))
            ty = int(round(y - s[3] * tail_dt))
            ix, iy = int(round(x)), int(round(y))

            tail_a = min(0.75, 0.25 + 0.50 * rem)
            head_a = min(1.0, 0.48 + 0.52 * rem)

            t_pre = (int(tail_col[0] * tail_a), int(tail_col[1] * tail_a), int(tail_col[2] * tail_a))
            h_pre = (int(head_col[0] * head_a), int(head_col[1] * head_a), int(head_col[2] * head_a))

            cv2.line(layer, (tx, ty), (mx, my), t_pre, 1, cv2.LINE_AA)
            cv2.line(alpha_mask, (tx, ty), (mx, my), int(255 * tail_a), 1, cv2.LINE_AA)

            cv2.line(layer, (mx, my), (ix, iy), h_pre, 1, cv2.LINE_AA)
            cv2.line(alpha_mask, (mx, my), (ix, iy), int(255 * head_a), 1, cv2.LINE_AA)

            # Seçili kıvılcımların ucunda ince buz kristali parıltısı
            if s[6] and rem > 0.35 and 2 <= ix < w - 2 and 2 <= iy < h - 2:
                tip_col = (255, 232, 145)
                t_col = (int(tip_col[0] * head_a), int(tip_col[1] * head_a), int(tip_col[2] * head_a))
                cv2.line(layer, (ix - 2, iy), (ix + 2, iy), t_col, 1, cv2.LINE_AA)
                cv2.line(layer, (ix, iy - 2), (ix, iy + 2), t_col, 1, cv2.LINE_AA)
                cv2.line(alpha_mask, (ix - 2, iy), (ix + 2, iy), int(255 * head_a), 1, cv2.LINE_AA)
                cv2.line(alpha_mask, (ix, iy - 2), (ix, iy + 2), int(255 * head_a), 1, cv2.LINE_AA)

            alive.append(s)

        self.sparks = alive
        if not alive:
            return frame

        # Premultiplied alfa harmanlama ile arka plan parlak olsa bile gerçek buz mavisi korunur
        inv_alpha = (255 - alpha_mask)[:, :, np.newaxis]
        bg = ((frame.astype(np.uint16) * inv_alpha) // 255).astype(np.uint8)
        out = cv2.add(bg, layer)

        # İnce çizginin etrafına beyaza kaçmayan hafif buz mavisi hale
        sheen = cv2.GaussianBlur(layer, (5, 5), 0)
        return cv2.addWeighted(out, 1.0, sheen, 0.38, 0)

class DustDisintegrationEffect:
    def __init__(self, dissolve_duration=0.28, max_particles=1800):
        self.dissolve_duration = dissolve_duration
        self.max_particles = max_particles
        self.active = False
        self.start_time = 0.0
        self.last_time = 0.0
        self.total_duration = 1.0

        self.orig_canvas = None
        self.orig_alpha = None
        self.dissolve_map = None

        self.px = None
        self.py = None
        self.vx = None
        self.vy = None
        self.spawn_times = None
        self.lifetimes = None
        self.sizes = None
        self.phases = None
        self.freqs = None
        self.base_colors = None

    def start(self, cx, cy, canvas, alpha_mask):
        ys, xs = np.where(alpha_mask > 25)
        if len(xs) == 0:
            return

        h, w = alpha_mask.shape
        self.orig_canvas = canvas.copy()
        self.orig_alpha = alpha_mask.copy()

        # Avuçtan dışa doğru organik ufalanma sırası için mesafe + yumuşatılmış gürültü haritası
        yy, xx = np.ogrid[:h, :w]
        dist = np.hypot(xx - cx, yy - cy).astype(np.float32)
        dist_norm = dist / max(float(dist.max()), 1.0)

        raw_noise = np.random.rand(h, w).astype(np.float32)
        smooth_noise = cv2.GaussianBlur(raw_noise, (21, 21), 0)
        n_min, n_max = float(smooth_noise.min()), float(smooth_noise.max())
        noise_norm = (smooth_noise - n_min) / max(n_max - n_min, 1e-5)

        combined = 0.55 * dist_norm + 0.45 * noise_norm
        drawn_vals = combined[ys, xs]
        d_min, d_max = float(drawn_vals.min()), float(drawn_vals.max())
        self.dissolve_map = np.clip((combined - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0)

        count = min(len(xs), self.max_particles)
        indices = np.random.choice(len(xs), size=count, replace=False)
        sx = xs[indices]
        sy = ys[indices]

        self.px = sx.astype(np.float32)
        self.py = sy.astype(np.float32)

        a = np.maximum(alpha_mask[sy, sx].astype(np.float32) / 255.0, 0.25)[:, np.newaxis]
        self.base_colors = np.clip(canvas[sy, sx].astype(np.float32) / a, 0, 255)

        self.spawn_times = self.dissolve_map[sy, sx] * self.dissolve_duration
        self.lifetimes = np.random.uniform(0.38, 0.68, size=count).astype(np.float32)
        self.sizes = np.random.choice([1, 2, 3], size=count, p=[0.45, 0.38, 0.17])
        self.phases = np.random.uniform(0, 2 * math.pi, size=count).astype(np.float32)
        self.freqs = np.random.uniform(4.0, 9.0, size=count).astype(np.float32)

        dx = self.px - float(cx)
        dy = self.py - float(cy)
        p_dist = np.hypot(dx, dy) + 1e-5
        puff_speed = np.random.uniform(95.0, 220.0, size=count).astype(np.float32)

        self.vx = (dx / p_dist) * puff_speed + np.random.uniform(25.0, 95.0, size=count).astype(np.float32)
        self.vy = (dy / p_dist) * puff_speed + np.random.uniform(-130.0, -35.0, size=count).astype(np.float32)

        self.total_duration = float((self.spawn_times + self.lifetimes).max()) + 0.05
        self.start_time = time.perf_counter()
        self.last_time = self.start_time
        self.active = True

    def update(self, canvas, alpha_mask):
        if not self.active:
            return

        now = time.perf_counter()
        elapsed = now - self.start_time
        dt = min(now - self.last_time, 0.05)
        self.last_time = now

        if elapsed >= self.total_duration:
            canvas[:] = 0
            alpha_mask[:] = 0
            self.active = False
            return

        fade_band = 0.16
        sweep = elapsed / max(self.dissolve_duration, 1e-5)
        if sweep <= 1.0 + fade_band:
            keep = np.clip((self.dissolve_map + fade_band - sweep) / fade_band, 0.0, 1.0)
            canvas[:] = (self.orig_canvas.astype(np.float32) * keep[:, :, np.newaxis]).astype(np.uint8)
            alpha_mask[:] = (self.orig_alpha.astype(np.float32) * keep).astype(np.uint8)
        else:
            canvas[:] = 0
            alpha_mask[:] = 0

        age = elapsed - self.spawn_times
        alive = (age >= 0.0) & (age < self.lifetimes)
        if np.any(alive):
            drag = max(0.0, 1.0 - 1.9 * dt)
            swirl = np.sin(age[alive] * self.freqs[alive] + self.phases[alive]) * 90.0

            self.vx[alive] = (self.vx[alive] + (65.0 + swirl) * dt) * drag
            self.vy[alive] = (self.vy[alive] - 85.0 * dt) * drag

            self.px[alive] += self.vx[alive] * dt
            self.py[alive] += self.vy[alive] * dt

    def render_overlay(self, frame):
        if not self.active:
            return frame

        elapsed = time.perf_counter() - self.start_time
        age = elapsed - self.spawn_times
        alive = (age >= 0.0) & (age < self.lifetimes)
        if not np.any(alive):
            return frame

        h, w = frame.shape[:2]
        particle_layer = np.zeros_like(frame)

        rem = 1.0 - (age[alive] / self.lifetimes[alive])
        ix = np.rint(self.px[alive]).astype(np.int32)
        iy = np.rint(self.py[alive]).astype(np.int32)
        sizes = self.sizes[alive]

        valid = (ix >= 1) & (ix < w - 1) & (iy >= 1) & (iy < h - 1)
        if not np.any(valid):
            return frame

        ix = ix[valid]
        iy = iy[valid]
        rem = rem[valid]
        sizes = sizes[valid]
        base_col = self.base_colors[alive][valid]

        spark = np.clip((rem - 0.72) / 0.28, 0.0, 1.0)[:, np.newaxis]
        fade = (rem ** 1.25)[:, np.newaxis]
        ember_white = np.array([200.0, 238.0, 255.0], dtype=np.float32)

        colors = np.clip(base_col * fade + ember_white * spark * 0.75, 0, 255).astype(np.uint8)
        particle_layer[iy, ix] = colors

        med = (sizes >= 2) & (rem > 0.25)
        if np.any(med):
            mx, my, mc = ix[med], iy[med], colors[med]
            particle_layer[my, mx + 1] = mc
            particle_layer[my + 1, mx] = mc
            particle_layer[my + 1, mx + 1] = mc

        big = (sizes == 3) & (rem > 0.45)
        if np.any(big):
            bx, by, bc = ix[big], iy[big], (colors[big].astype(np.uint16) * 7 // 10).astype(np.uint8)
            particle_layer[by - 1, bx] = bc
            particle_layer[by, bx - 1] = bc

        bloom = cv2.GaussianBlur(particle_layer, (7, 7), 0)
        glow_layer = cv2.addWeighted(particle_layer, 1.0, bloom, 0.9, 0)
        return cv2.add(frame, glow_layer)