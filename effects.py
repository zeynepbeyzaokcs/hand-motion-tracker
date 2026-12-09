import math
import time
import cv2
import numpy as np


class DustDisintegrationEffect:
    def __init__(self, dissolve_duration=0.45, max_particles=1600):
        self.dissolve_duration = dissolve_duration
        self.max_particles = max_particles
        self.active = False
        self.start_time = 0.0
        self.last_time = 0.0
        self.total_duration = 1.2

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

        # Premultiplied kenar piksellerinin gerçek parlaklığını geri kazan
        a = np.maximum(alpha_mask[sy, sx].astype(np.float32) / 255.0, 0.25)[:, np.newaxis]
        self.base_colors = np.clip(canvas[sy, sx].astype(np.float32) / a, 0, 255)

        # Her parçacık tam bulunduğu çizgi parçası erirken kopar
        self.spawn_times = self.dissolve_map[sy, sx] * self.dissolve_duration
        self.lifetimes = np.random.uniform(0.38, 0.68, size=count).astype(np.float32)
        self.sizes = np.random.choice([1, 2, 3], size=count, p=[0.45, 0.38, 0.17])
        self.phases = np.random.uniform(0, 2 * math.pi, size=count).astype(np.float32)
        self.freqs = np.random.uniform(4.0, 9.0, size=count).astype(np.float32)

        # Avuç merkezinden dışa "puff" darbesi + yukarı/sağa rüzgar savrulması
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

        # Kopma anında parlak kıvılcım, ardından küle dönerek sönümleme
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