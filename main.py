"""Программный 3D-рендерер сцены с аэроглиссером: OBJ -> матрицы -> освещение -> Z-буфер -> GIF.

Реализованы вручную:
- загрузка OBJ с веерной триангуляцией и разбором материалов;
- преобразования модели (Ry @ Rz @ Rx + перенос) и базис камеры по 3 углам взгляда;
- модель освещения Ламберта + блики Блинна–Фонга + атмосферная дымка;
- отсечение ближней плоскостью (Сазерленд–Ходжман) и перспективная проекция;
- растеризация треугольников через барицентрические координаты с Z-буфером (1/z).

Для высокой скорости автоматически компилируется и подключается C-модуль rasterizer.c
(через ctypes); при отсутствии компилятора используется эквивалентный NumPy-растеризатор.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import math
import platform
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 800, 600
FOCAL = 650.0
CENTER_X = WIDTH * 0.5
CENTER_Y = HEIGHT * 0.52
NEAR = 0.4
FPS = 12

# Свойства материалов: (R, G, B), spec_strength, shininess, emissive
MATERIAL_PROPS: dict[str, tuple[tuple[int, int, int], float, float, float]] = {
    # Материалы airboat.obj
    "bluteal": ((36, 158, 206), 0.65, 34.0, 0.0),      # глянцевый корпус и рули
    "black": ((46, 52, 60), 0.28, 18.0, 0.0),          # рама, сиденье, опоры
    "silver": ((214, 222, 230), 0.85, 44.0, 0.0),      # двигатель, вал, втулка
    "dkdkgrey": ((92, 98, 108), 0.40, 24.0, 0.0),      # головки цилиндров, впуск
    "bronze": ((202, 140, 74), 0.72, 36.0, 0.0),       # выхлопные коллекторы
    "dkteal": ((24, 100, 118), 0.52, 30.0, 0.0),       # лопасти винта
    "red": ((218, 54, 48), 0.50, 28.0, 0.0),           # рукоятка газа / акценты
    "default": ((162, 174, 184), 0.55, 32.0, 0.0),     # защитное ограждение винта
    # Материалы landscape.obj
    "water": ((30, 116, 152), 0.88, 28.0, 0.0),
    "water_deep": ((22, 90, 126), 0.88, 32.0, 0.0),
    "water_shallow": ((54, 142, 162), 0.75, 28.0, 0.0),
    "sand": ((198, 178, 134), 0.06, 8.0, 0.0),
    "mud": ((124, 104, 76), 0.08, 10.0, 0.0),
    "grass": ((74, 130, 68), 0.05, 8.0, 0.0),
    "grass_dark": ((54, 104, 54), 0.05, 8.0, 0.0),
    "hill": ((62, 108, 66), 0.04, 6.0, 0.0),
    "wood": ((134, 88, 52), 0.08, 10.0, 0.0),
    "wood_dark": ((86, 56, 34), 0.07, 10.0, 0.0),
    "wood_light": ((170, 124, 78), 0.09, 10.0, 0.0),
    "roof": ((158, 66, 48), 0.10, 12.0, 0.0),
    "window": ((252, 224, 136), 0.20, 16.0, 0.55),
    "lantern": ((255, 234, 148), 0.20, 16.0, 0.65),
    "leaf": ((62, 124, 66), 0.06, 8.0, 0.0),
    "leaf_dark": ((42, 88, 52), 0.05, 8.0, 0.0),
    "reed": ((110, 142, 66), 0.06, 8.0, 0.0),
    "cattail": ((94, 58, 34), 0.05, 8.0, 0.0),
    "rock": ((134, 138, 134), 0.10, 12.0, 0.0),
    "rock_dark": ((96, 102, 100), 0.10, 12.0, 0.0),
    "buoy_red": ((212, 60, 50), 0.35, 24.0, 0.0),
    "buoy_white": ((238, 238, 234), 0.30, 22.0, 0.0),
}


def load_obj(path: Path, default_material: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Загрузка вершин и граней OBJ с веерной триангуляцией многоугольников."""
    vertices: list[list[float]] = []
    faces: list[tuple[int, int, int]] = []
    materials: list[str] = []
    active = default_material
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            tokens = line.split()
            if not tokens:
                continue
            cmd = tokens[0]
            if cmd == "v" and len(tokens) >= 4:
                vertices.append([float(tokens[1]), float(tokens[2]), float(tokens[3])])
            elif cmd == "usemtl" and len(tokens) >= 2:
                active = tokens[1]
            elif cmd == "f" and len(tokens) >= 4:
                ids = []
                for tok in tokens[1:]:
                    idx = int(tok.split("/")[0])
                    ids.append(idx - 1 if idx > 0 else len(vertices) + idx)
                for j in range(1, len(ids) - 1):
                    faces.append((ids[0], ids[j], ids[j + 1]))
                    materials.append(active)
    if not vertices or not faces:
        raise ValueError(f"Нет геометрии в {path}")
    return (
        np.asarray(vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.int32),
        materials,
    )


def build_material_arrays(material_names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Преобразует список имён материалов в векторизованные NumPy-массивы."""
    n = len(material_names)
    base_rgb = np.empty((n, 3), dtype=np.float64)
    ks = np.empty(n, dtype=np.float64)
    shininess = np.empty(n, dtype=np.float64)
    emissive = np.empty(n, dtype=np.float64)
    default_prop = ((160, 165, 170), 0.15, 12.0, 0.0)
    for i, name in enumerate(material_names):
        rgb, s, sh, em = MATERIAL_PROPS.get(name, default_prop)
        base_rgb[i] = rgb
        ks[i] = s
        shininess[i] = sh
        emissive[i] = em
    return base_rgb, ks, shininess, emissive


def rotation_airboat(roll_deg: float, yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Матрица ориентации аэроглиссера: Ry(yaw) @ Rz(pitch) @ Rx(roll).

    - Rx(roll): крен вокруг продольной оси +X (нос);
    - Rz(pitch): тангаж вокруг поперечной оси +Z (подъём носа);
    - Ry(yaw): рыскание (курс) вокруг вертикальной оси +Y.
    """
    rx, ry, rz = np.deg2rad([roll_deg, yaw_deg, pitch_deg])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return my @ mz @ mx


def camera_basis(sample: dict[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Вычисляет положение камеры и ортонормированный базис (right, up, forward)."""
    yaw, pitch, roll = np.deg2rad([
        float(sample["look_yaw_deg"]),
        float(sample["look_pitch_deg"]),
        float(sample["look_roll_deg"]),
    ])
    forward = np.array([
        math.cos(pitch) * math.sin(yaw),
        math.sin(pitch),
        math.cos(pitch) * math.cos(yaw),
    ], dtype=np.float64)
    right = np.cross(np.array([0.0, 1.0, 0.0]), forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    right_roll = right * math.cos(roll) + up * math.sin(roll)
    up_roll = up * math.cos(roll) - right * math.sin(roll)
    eye = np.array([
        float(sample["observer_x"]),
        float(sample["observer_y"]),
        float(sample["observer_z"]),
    ], dtype=np.float64)
    return eye, right_roll, up_roll, forward


def world_to_camera(
    points: np.ndarray,
    eye: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
) -> np.ndarray:
    """Перевод вершин из мировых координат в систему координат камеры."""
    rel = points - eye
    basis = np.column_stack((right, up, forward))
    return rel @ basis


def load_c_rasterizer():
    """Компилирует (при необходимости) и загружает C-ускоритель rasterizer.c."""
    src = HERE / "rasterizer.c"
    if not src.exists():
        return None
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    lib_path = HERE / f"_rasterizer{ext}"
    need_build = (not lib_path.exists()) or (src.stat().st_mtime > lib_path.stat().st_mtime)
    if need_build:
        compiler = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        if compiler is None:
            return None
        cmd = [compiler, "-O3", "-shared", "-fPIC", str(src), "-lm", "-o", str(lib_path)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[Предупреждение] Не удалось скомпилировать rasterizer.c: {res.stderr.strip()}")
            return None
    lib = ctypes.CDLL(str(lib_path))
    lib.rasterize_mesh.argtypes = [
        ctypes.c_void_p,  # uint8_t *rgb
        ctypes.c_void_p,  # float *zbuf
        ctypes.c_int,     # width
        ctypes.c_int,     # height
        ctypes.c_double,  # focal
        ctypes.c_double,  # cx
        ctypes.c_double,  # cy
        ctypes.c_double,  # near_z
        ctypes.c_void_p,  # const double *cam_tris
        ctypes.c_void_p,  # const uint8_t *colors
        ctypes.c_int,     # n_tris
    ]
    lib.rasterize_mesh.restype = None
    return lib


def clip_near_py(vertices: np.ndarray) -> list[np.ndarray]:
    """Отсечение треугольника плоскостью z = NEAR (Сазерленд–Ходжман, NumPy fallback)."""
    result = []
    n = len(vertices)
    for i in range(n):
        a, b = vertices[i - 1], vertices[i]
        va, vb = a[2] >= NEAR, b[2] >= NEAR
        if va != vb:
            t = (NEAR - a[2]) / (b[2] - a[2])
            p = a + t * (b - a)
            p[2] = NEAR
            result.append(p)
        if vb:
            result.append(b)
    return result


def rasterize_mesh_numpy(
    rgb: np.ndarray,
    zbuf: np.ndarray,
    cam_tris: np.ndarray,
    colors: np.ndarray,
) -> None:
    """Эталонная программная растеризация на чистом NumPy (барицентрические координаты + 1/z)."""
    for idx in range(len(cam_tris)):
        tri = cam_tris[idx]
        if tri[0, 2] < NEAR and tri[1, 2] < NEAR and tri[2, 2] < NEAR:
            continue
        if tri[0, 2] >= NEAR and tri[1, 2] >= NEAR and tri[2, 2] >= NEAR:
            sub_tris = (tri,)
        else:
            poly = clip_near_py(tri)
            if len(poly) < 3:
                continue
            sub_tris = tuple(
                np.asarray([poly[0], poly[j], poly[j + 1]], dtype=np.float64)
                for j in range(1, len(poly) - 1)
            )
        col = colors[idx]
        for st in sub_tris:
            inv_z = 1.0 / st[:, 2]
            sx = CENTER_X + FOCAL * st[:, 0] * inv_z
            sy = CENTER_Y - FOCAL * st[:, 1] * inv_z
            min_x = max(0, int(math.floor(sx.min())))
            max_x = min(WIDTH - 1, int(math.ceil(sx.max())))
            min_y = max(0, int(math.floor(sy.min())))
            max_y = min(HEIGHT - 1, int(math.ceil(sy.max())))
            if min_x > max_x or min_y > max_y:
                continue
            ax, bx, cx = sx[0], sx[1], sx[2]
            ay, by, cy = sy[0], sy[1], sy[2]
            area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if abs(area) < 1e-6:
                continue
            xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
            ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
            xx, yy = np.meshgrid(xs, ys)
            w1 = ((xx - ax) * (cy - ay) - (yy - ay) * (cx - ax)) / area
            w2 = ((bx - ax) * (yy - ay) - (by - ay) * (xx - ax)) / area
            w0 = 1.0 - w1 - w2
            inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            if not np.any(inside):
                continue
            iz = (w0 * inv_z[0] + w1 * inv_z[1] + w2 * inv_z[2]).astype(np.float32)
            tile_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
            vis = inside & (iz > tile_z + 1e-7)
            if np.any(vis):
                tile_z[vis] = iz[vis]
                rgb[min_y : max_y + 1, min_x : max_x + 1][vis] = col


def make_sky_background(light_y: float) -> tuple[np.ndarray, np.ndarray]:
    """Градиент неба, мягко меняющий теплоту в зависимости от высоты источника света."""
    sun_factor = np.clip((light_y - 12.0) / 28.0, 0.0, 1.0)
    top_col = np.array([76 + 26 * sun_factor, 134 + 34 * sun_factor, 198 + 26 * sun_factor])
    hor_col = np.array([224 - 16 * sun_factor, 212 + 16 * sun_factor, 214 + 26 * sun_factor])
    t = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float64)[:, None] ** 0.85
    grad = np.clip(top_col * (1.0 - t) + hor_col * t, 0, 255).astype(np.uint8)
    bg = np.broadcast_to(grad[:, None, :], (HEIGHT, WIDTH, 3)).copy()
    return bg, hor_col


def draw_sun_marker(
    rgb: np.ndarray,
    zbuf: np.ndarray,
    light_cam: np.ndarray,
) -> None:
    """Отрисовывает мягкий солнечный диск, если источник света попадает в поле зрения."""
    if light_cam[2] < NEAR + 1.0:
        return
    inv_z = 1.0 / light_cam[2]
    sx = CENTER_X + FOCAL * light_cam[0] * inv_z
    sy = CENTER_Y - FOCAL * light_cam[1] * inv_z
    radius = 22
    if sx < -radius or sx >= WIDTH + radius or sy < -radius or sy >= HEIGHT + radius:
        return
    x0, x1 = max(0, int(sx - radius)), min(WIDTH - 1, int(sx + radius))
    y0, y1 = max(0, int(sy - radius)), min(HEIGHT - 1, int(sy + radius))
    xs = np.arange(x0, x1 + 1, dtype=np.float64) - sx
    ys = np.arange(y0, y1 + 1, dtype=np.float64) - sy
    dist = np.hypot(xs[None, :], ys[:, None])
    mask = (dist <= radius) & (zbuf[y0 : y1 + 1, x0 : x1 + 1] < inv_z)
    if not np.any(mask):
        return
    glow = np.clip(1.0 - dist / radius, 0.0, 1.0) ** 1.6
    core = np.clip(1.0 - dist / 8.0, 0.0, 1.0)
    alpha = np.clip(glow * 0.72 + core * 0.65, 0.0, 1.0) * mask
    sun_col = np.array([255.0, 246.0, 204.0])
    patch = rgb[y0 : y1 + 1, x0 : x1 + 1].astype(np.float64)
    patch = patch * (1.0 - alpha[:, :, None]) + sun_col * alpha[:, :, None]
    rgb[y0 : y1 + 1, x0 : x1 + 1] = np.clip(patch, 0, 255).astype(np.uint8)


def render_frame(
    sample: dict[str, str],
    boat_verts: np.ndarray,
    boat_faces: np.ndarray,
    land_verts: np.ndarray,
    land_faces: np.ndarray,
    mat_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    c_lib,
) -> Image.Image:
    base_rgb, ks, shininess, emissive = mat_arrays

    # 1. Преобразование модели аэроглиссера в мировые координаты
    rot = rotation_airboat(
        float(sample["model_rx_deg"]),
        float(sample["model_ry_deg"]),
        float(sample["model_rz_deg"]),
    )
    center = np.array([
        float(sample["center_x"]),
        float(sample["center_y"]),
        float(sample["center_z"]),
    ], dtype=np.float64)
    boat_world = boat_verts @ rot.T + center

    world_verts = np.vstack((boat_world, land_verts))
    all_faces = np.vstack((boat_faces, land_faces + len(boat_verts)))

    # 2. Координаты камеры и преобразование вершин
    eye, right, up, forward = camera_basis(sample)
    cam_verts = world_to_camera(world_verts, eye, right, up, forward)

    world_tris = world_verts[all_faces]
    cam_tris = cam_verts[all_faces]

    # 3. Вычисление нормалей и освещения (Ambient + Lambert + Blinn-Phong + атмосферная дымка)
    e1 = world_tris[:, 1] - world_tris[:, 0]
    e2 = world_tris[:, 2] - world_tris[:, 0]
    normals = np.cross(e1, e2)
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-9

    # Отбрасываем вырожденные и полностью находящиеся за ближней плоскостью треугольники
    in_front = np.any(cam_tris[:, :, 2] >= NEAR, axis=1)
    keep = valid & in_front
    if not np.any(keep):
        bg, _ = make_sky_background(float(sample["light_y"]))
        return Image.fromarray(bg, mode="RGB")

    w_tris = world_tris[keep]
    c_tris = np.ascontiguousarray(cam_tris[keep], dtype=np.float64)
    n_vec = normals[keep] / lengths[keep, None]
    f_rgb = base_rgb[keep]
    f_ks = ks[keep]
    f_sh = shininess[keep]
    f_em = emissive[keep]

    face_centers = w_tris.mean(axis=1)
    to_view = eye - face_centers
    view_dist = np.linalg.norm(to_view, axis=1, keepdims=True)
    v_dir = to_view / np.maximum(view_dist, 1e-9)

    # Ориентируем нормаль в сторону камеры (двусторонние грани OBJ без инверсии теней)
    flip = np.sum(n_vec * v_dir, axis=1) < 0.0
    n_vec[flip] *= -1.0

    light_pos = np.array([
        float(sample["light_x"]),
        float(sample["light_y"]),
        float(sample["light_z"]),
    ], dtype=np.float64)
    to_light = light_pos - face_centers
    l_dir = to_light / np.maximum(np.linalg.norm(to_light, axis=1, keepdims=True), 1e-9)

    # Диффузная составляющая Ламберта + небесное заполнение снизу/сверху (hemisphere ambient)
    ndotl = np.maximum(0.0, np.sum(n_vec * l_dir, axis=1))
    hemi = 0.20 + 0.11 * np.clip(n_vec[:, 1], -1.0, 1.0)
    # Тёплый солнечный свет и прохладная тень от неба
    sun_tint = np.array([1.08, 1.01, 0.90])
    sky_tint = np.array([0.78, 0.88, 1.06])

    # Блик Блинна–Фонга
    half_vec = l_dir + v_dir
    half_vec /= np.maximum(np.linalg.norm(half_vec, axis=1, keepdims=True), 1e-9)
    ndoth = np.maximum(0.0, np.sum(n_vec * half_vec, axis=1))
    spec = f_ks * np.power(ndoth, f_sh) * (ndotl > 0.0)

    lit = (
        f_rgb * (hemi[:, None] * sky_tint + (0.88 * ndotl)[:, None] * sun_tint + f_em[:, None])
        + (255.0 * spec)[:, None] * sun_tint
    )

    # Лёгкая атмосферная дымка для дальних холмов (даёт глубину сцене)
    bg, fog_col = make_sky_background(light_pos[1])
    fog = np.clip((view_dist[:, 0] - 58.0) / 150.0, 0.0, 0.55)[:, None]
    lit = lit * (1.0 - fog) + fog_col * fog
    colors = np.ascontiguousarray(np.clip(lit, 0, 255).astype(np.uint8))

    # 4. Растеризация в буфер кадра с Z-буфером (1/z)
    zbuf = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    if c_lib is not None:
        c_lib.rasterize_mesh(
            bg.ctypes.data,
            zbuf.ctypes.data,
            WIDTH,
            HEIGHT,
            FOCAL,
            CENTER_X,
            CENTER_Y,
            NEAR,
            c_tris.ctypes.data,
            colors.ctypes.data,
            len(c_tris),
        )
    else:
        rasterize_mesh_numpy(bg, zbuf, c_tris, colors)

    # 5. Отрисовка солнечного диска источника света (если он в кадре)
    light_cam = world_to_camera(light_pos[None, :], eye, right, up, forward)[0]
    draw_sun_marker(bg, zbuf, light_cam)

    return Image.fromarray(bg, mode="RGB")


def add_hud(image: Image.Image, sample: dict[str, str], frame_idx: int, total: int) -> None:
    """Компактная информационная плашка в углу кадра с точным подбором ширины."""
    draw = ImageDraw.Draw(image)
    t = float(sample["time_s"])
    lx, ly, lz = float(sample["light_x"]), float(sample["light_y"]), float(sample["light_z"])
    font_candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    font = ImageFont.load_default()
    for fp in font_candidates:
        if Path(fp).exists():
            try:
                font = ImageFont.truetype(fp, size=14)
                break
            except OSError:
                continue
    label = f"3D AIRBOAT  |  t = {t:0.2f} s  ({frame_idx:02d}/{total})  |  L=({lx:+.0f},{ly:.0f},{lz:+.0f})"
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 14, 9
    x0, y0 = 14, 14
    draw.rounded_rectangle(
        (x0, y0, x0 + tw + 2 * pad_x, y0 + th + 2 * pad_y),
        radius=8,
        fill=(20, 32, 42),
    )
    draw.text((x0 + pad_x, y0 + pad_y - bbox[1]), label, fill=(244, 246, 248), font=font)


def main() -> None:
    parser = argparse.ArgumentParser(description="Программный 3D-рендер аэроглиссера в заводи.")
    parser.add_argument(
        "--keyframes",
        action="store_true",
        help="Отрендерить только 3 контрольных кадра (первый, средний, последний) для проверки.",
    )
    parser.add_argument(
        "--no-c",
        action="store_true",
        help="Принудительно использовать чистый NumPy-растеризатор без C-ускорения.",
    )
    args = parser.parse_args()

    for filename in ("airboat.obj", "landscape.obj", "timeline.csv"):
        if not (HERE / filename).exists():
            raise FileNotFoundError(f"Не найден файл {filename}")

    boat_verts, boat_faces, boat_mats = load_obj(HERE / "airboat.obj", "default")
    land_verts, land_faces, land_mats = load_obj(HERE / "landscape.obj", "grass")
    mat_arrays = build_material_arrays(boat_mats + land_mats)

    with (HERE / "timeline.csv").open(newline="", encoding="utf-8") as f:
        timeline = list(csv.DictReader(f))
    if not timeline:
        raise ValueError("Файл timeline.csv пуст")

    c_lib = None if args.no_c else load_c_rasterizer()
    backend = "C (ctypes)" if c_lib is not None else "NumPy"
    print(
        f"Сцена: airboat ({len(boat_faces)} треуг.) + landscape ({len(land_faces)} треуг.) "
        f"= {len(boat_faces) + len(land_faces)} треуг. | {WIDTH}x{HEIGHT} | бэкенд: {backend}"
    )

    t0 = time.perf_counter()
    if args.keyframes:
        n = len(timeline)
        picks = [
            (0, "keyframe_first.png"),
            (n // 2, "keyframe_mid.png"),
            (n - 1, "keyframe_last.png"),
        ]
        for idx, out_name in picks:
            img = render_frame(
                timeline[idx], boat_verts, boat_faces, land_verts, land_faces, mat_arrays, c_lib
            )
            add_hud(img, timeline[idx], idx + 1, n)
            img.save(HERE / out_name)
            print(f"Сохранён контрольный кадр {out_name} (индекс {idx})")
        print(f"Время рендера 3 кадров: {time.perf_counter() - t0:.2f} с")
        return

    frames: list[Image.Image] = []
    n = len(timeline)
    for i, sample in enumerate(timeline, start=1):
        img = render_frame(
            sample, boat_verts, boat_faces, land_verts, land_faces, mat_arrays, c_lib
        )
        add_hud(img, sample, i, n)
        frames.append(img)
        print(f"Кадр {i:02d}/{n}", end="\r", flush=True)

    render_dt = time.perf_counter() - t0
    print(f"\nОтрендерено {n} кадров за {render_dt:.2f} с ({render_dt / n * 1000:.1f} мс/кадр)")

    frames[0].save(HERE / "preview.png")

    # Оптимизация палитры для компактного и чёткого GIF (< 15 МБ)
    gif_frames = [
        fr.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
        for fr in frames
    ]
    out_gif = HERE / "airboat_animation.gif"
    gif_frames[0].save(
        out_gif,
        save_all=True,
        append_images=gif_frames[1:],
        duration=round(1000 / FPS),
        loop=0,
        optimize=True,
    )
    size_mb = out_gif.stat().st_size / (1024 * 1024)
    print(f"Готово: {out_gif.name} ({size_mb:.2f} МБ, {n} кадров, {FPS} кадр/с)")


if __name__ == "__main__":
    main()
