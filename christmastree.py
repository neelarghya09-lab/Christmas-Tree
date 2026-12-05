import math
import time
import tkinter as tk
import numpy as np


def unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(norm == 0, 0, v / norm)


class Parts:

    def __init__(self):
        self.P = []
        self.N = []
        self.C = []
        self.K = []
        self.T = []
        self.PH = []
        self.SH = []

    def add(self, p, n, col, kind, t0=0.0, ph=0.0, shine=0.0):
        p = np.asarray(p, float)
        m = len(p)
        self.P.append(p)
        self.N.append(unit(np.broadcast_to(n, p.shape)))
        self.C.append(np.broadcast_to(col, (m, 3)))
        self.K.append(np.full(m, kind))
        self.T.append(np.full(m, t0))
        self.PH.append(np.full(m, ph))
        self.SH.append(np.full(m, shine))

    def build(self):
        return (
            np.vstack(self.P),
            np.vstack(self.N),
            np.vstack(self.C),
            np.concatenate(self.K),
            np.concatenate(self.T),
            np.concatenate(self.PH),
            np.concatenate(self.SH),
        )


def generate_scene():
    parts = Parts()
    rng = np.random.default_rng(42)

    # 1. Tree foliage (layered cones)
    num_tree_pts = 8500
    t = rng.random(num_tree_pts)
    y = -1.2 + 2.4 * t
    tier = (t * 7) % 1.0
    max_r = (1.0 - t) * 1.1 * (0.65 + 0.35 * (1.0 - tier))
    r = max_r * np.sqrt(rng.uniform(0.3, 1.0, num_tree_pts))
    theta = rng.uniform(0, 2 * np.pi, num_tree_pts)

    px = r * np.cos(theta)
    pz = r * np.sin(theta)
    p_tree = np.column_stack([px, y, pz])
    n_tree = np.column_stack([np.cos(theta), np.full(num_tree_pts, 0.4), np.sin(theta)])

    greens = np.zeros((num_tree_pts, 3))
    greens[:, 0] = rng.integers(15, 55, num_tree_pts)
    greens[:, 1] = rng.integers(120, 215, num_tree_pts)
    greens[:, 2] = rng.integers(35, 80, num_tree_pts)
    parts.add(p_tree, n_tree, greens, kind=0, shine=0.2)

    # 2. Snow cap on top of the tree
    num_snow = 600
    st = rng.uniform(0.84, 0.98, num_snow)
    sy = -1.2 + 2.4 * st
    sr = (1.0 - st) * 1.15 * np.sqrt(rng.uniform(0.5, 1.0, num_snow))
    stheta = rng.uniform(0, 2 * np.pi, num_snow)
    p_snow = np.column_stack([sr * np.cos(stheta), sy, sr * np.sin(stheta)])
    n_snow = np.column_stack([np.cos(stheta), np.full(num_snow, 0.8), np.sin(stheta)])
    parts.add(p_snow, n_snow, [235, 245, 255], kind=1, shine=0.6)

    # 3. Ground snow / grid base
    gx = np.linspace(-2.5, 2.5, 85)
    gz = np.linspace(-2.5, 2.5, 65)
    GX, GZ = np.meshgrid(gx, gz)
    GX, GZ = GX.ravel(), GZ.ravel()
    GY = np.full_like(GX, -1.25)
    p_ground = np.column_stack([GX, GY, GZ])
    n_ground = np.column_stack([np.zeros_like(GX), np.ones_like(GX), np.zeros_like(GX)])
    parts.add(p_ground, n_ground, [110, 125, 145], kind=2, shine=0.1)

    # 4. Falling snow particles
    num_flakes = 450
    fx = rng.uniform(-2.5, 2.5, num_flakes)
    fy = rng.uniform(-1.2, 1.8, num_flakes)
    fz = rng.uniform(-2.5, 2.5, num_flakes)
    p_flakes = np.column_stack([fx, fy, fz])
    parts.add(p_flakes, [0, 1, 0], [220, 230, 255], kind=3, ph=rng.uniform(0, 10, num_flakes))

    # 5. Glowing 3D Star on top (core + rays)
    star_center_y = 1.28
    spike_dirs = []
    for i in range(5):
        a = i * (2 * np.pi / 5) + np.pi / 2
        spike_dirs.append([math.cos(a), math.sin(a), 0.0])
    spike_dirs.extend([[0.0, 0.0, 0.65], [0.0, 0.0, -0.65]])
    spike_dirs = np.array(spike_dirs)

    star_pts = []
    star_cols = []
    for d in spike_dirs:
        steps = np.linspace(0, 0.22, 45)
        for s in steps:
            jitter = rng.normal(0, 0.012 * (1.0 - s / 0.25), 3)
            pt = d * s + jitter
            pt[1] += star_center_y
            star_pts.append(pt)
            t_col = s / 0.22
            col = [
                255,
                int(255 - 40 * t_col),
                int(220 * (1.0 - t_col) + 40 * t_col),
            ]
            star_cols.append(col)

    halo_pts = rng.normal(0, 0.14, (220, 3))
    halo_pts[:, 1] += star_center_y
    star_pts.extend(halo_pts)
    star_cols.extend([[255, 200, 70]] * 220)

    star_pts = np.array(star_pts)
    star_cols = np.array(star_cols)
    parts.add(star_pts, [0, 0, -1], star_cols, kind=4, shine=1.0)

    return parts.build()


class TreeWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("3D Christmas Tree")
        self.root.configure(bg="#060912")

        # Internal render resolution scaled up 2x for crisp, glowing pixels
        self.W = 400
        self.H = 400
        self.scale = 2

        self.P, self.N, self.C, self.K, self.T, self.PH, self.SH = generate_scene()

        self.canvas = tk.Canvas(
            root,
            width=self.W * self.scale,
            height=self.H * self.scale,
            bg="#060912",
            highlightthickness=0,
        )
        self.canvas.pack()

        self.photo = tk.PhotoImage(width=self.W, height=self.H)
        self.img_item = self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.hud_text = self.canvas.create_text(
            16,
            self.H * self.scale - 20,
            anchor=tk.SW,
            fill="#8899aa",
            font=("Consolas", 10),
            text="",
        )

        # Precompute light vector
        lx, ly, lz = 0.5, 0.7, -0.5
        l_len = math.sqrt(lx * lx + ly * ly + lz * lz)
        self.light = (lx / l_len, ly / l_len, lz / l_len)

        self.angle = 0.0
        self.start_time = time.time()
        self.update_frame()

    def update_frame(self):
        frame_start = time.time()
        t_elapsed = frame_start - self.start_time

        pts = self.P.copy()
        snow_mask = self.K == 3
        pts[snow_mask, 1] = ((pts[snow_mask, 1] - t_elapsed * 0.4 + 1.2) % 3.0) - 1.2

        # Rotation around Y-axis
        ca, sa = math.cos(self.angle), math.sin(self.angle)
        rx = pts[:, 0] * ca - pts[:, 2] * sa
        rz = pts[:, 0] * sa + pts[:, 2] * ca
        ry = pts[:, 1]

        nx = self.N[:, 0] * ca - self.N[:, 2] * sa
        nz = self.N[:, 0] * sa + self.N[:, 2] * ca
        ny = self.N[:, 1]

        # Camera projection (1:1 pixel aspect ratio)
        cam_dist = 3.8
        z_depth = rz + cam_dist
        valid = z_depth > 0.5

        fov = self.H * 1.15
        sx = (self.W / 2 + (rx[valid] * fov) / z_depth[valid]).astype(int)
        sy = (self.H / 2 - (ry[valid] * fov) / z_depth[valid]).astype(int)

        in_bounds = (sx >= 1) & (sx < self.W - 1) & (sy >= 1) & (sy < self.H - 1)
        sx, sy = sx[in_bounds], sy[in_bounds]
        z_val = z_depth[valid][in_bounds]
        nx_v, ny_v, nz_v = nx[valid][in_bounds], ny[valid][in_bounds], nz[valid][in_bounds]
        col_v = self.C[valid][in_bounds]
        kind_v = self.K[valid][in_bounds]

        # Lighting calculation
        lx, ly, lz = self.light
        diff = np.maximum(0.2, nx_v * lx + ny_v * ly + nz_v * lz)
        shade = np.clip(diff * (3.6 / z_val), 0.15, 1.0)

        star_pulse = 0.85 + 0.15 * math.sin(t_elapsed * 5.0)
        shade = np.where(kind_v == 4, star_pulse, shade)

        # Depth sorting (painter's algorithm: far to near)
        order = np.argsort(-z_val)
        sx = sx[order]
        sy = sy[order]
        sorted_col = np.clip((col_v[order] * shade[order, None]).astype(np.uint8), 0, 255)
        sorted_kind = kind_v[order]

        # Dark night-sky background RGB buffer
        img = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        img[:, :] = (6, 9, 18)

        # Draw points (2x2 pixel clusters for tree, snow, and star core so it looks lush)
        img[sy, sx] = sorted_col
        big_mask = (sorted_kind == 0) | (sorted_kind == 1) | (sorted_kind == 4)
        bsx, bsy, bcol = sx[big_mask], sy[big_mask], sorted_col[big_mask]
        img[bsy, bsx + 1] = bcol
        img[bsy + 1, bsx] = bcol

        # Write binary PPM directly to PhotoImage (fast, zero external libraries)
        header = f"P6 {self.W} {self.H} 255\n".encode("ascii")
        ppm_data = header + img.tobytes()
        self.photo = tk.PhotoImage(data=ppm_data, format="PPM")
        self.photo = self.photo.zoom(self.scale, self.scale)
        self.canvas.itemconfig(self.img_item, image=self.photo)

        deg = math.degrees(self.angle) % 360
        self.canvas.itemconfig(
            self.hud_text,
            text=f"rotation: {deg:06.2f}°  |  points: {len(sx):,}",
        )

        self.angle += 0.03
        elapsed_ms = int((time.time() - frame_start) * 1000)
        delay = max(1, 33 - elapsed_ms)
        self.root.after(delay, self.update_frame)


if __name__ == "__main__":
    root = tk.Tk()
    app = TreeWindow(root)
    root.mainloop()