"""Генерация временной сетки движения аэроглиссера, источника света и камеры.

Сохраняет 50 отсчётов (замкнутый цикл, 12 кадров/с, длительность ~4.17 с)
в файл timeline.csv. Все углы заданы в градусах.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_OBJ = HERE / "airboat.obj"
OUT_CSV = HERE / "timeline.csv"

SAMPLES = 50
FPS = 12

FIELDS = (
    "time_s",
    "center_x",
    "center_y",
    "center_z",
    "model_rx_deg",  # крен (roll вокруг продольной оси +X)
    "model_ry_deg",  # рыскание (yaw вокруг вертикальной оси +Y)
    "model_rz_deg",  # тангаж (pitch вокруг поперечной оси +Z)
    "light_x",
    "light_y",
    "light_z",
    "observer_x",
    "observer_y",
    "observer_z",
    "look_yaw_deg",
    "look_pitch_deg",
    "look_roll_deg",
)


def airboat_vertical_bounds() -> tuple[float, float]:
    """Читает min_y и max_y из airboat.obj для точной посадки корпуса на воду."""
    ys = []
    with MODEL_OBJ.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                ys.append(float(line.split()[2]))
    if not ys:
        raise ValueError(f"Не найдены вершины в {MODEL_OBJ}")
    return min(ys), max(ys)


def boat_xz(theta: float) -> tuple[float, float]:
    """Плавная замкнутая траектория аэроглиссера по воде вокруг центрального островка."""
    x = 26.0 * math.cos(theta) + 2.2 * math.sin(2.0 * theta)
    z = 18.5 * math.sin(theta)
    return x, z


def heading_rad_at(theta: float) -> float:
    """Направление курса (рыскание) по касательной к траектории в плоскости XZ.

    В локальной СК airboat.obj нос направлен вдоль +X.
    Поворот Ry(yaw) переводит +X в (cos(yaw), 0, -sin(yaw)),
    поэтому yaw = atan2(-vz, vx).
    """
    eps = 1e-4
    x0, z0 = boat_xz(theta - eps)
    x1, z1 = boat_xz(theta + eps)
    vx = (x1 - x0) / (2.0 * eps)
    vz = (z1 - z0) / (2.0 * eps)
    return math.atan2(-vz, vx)


def wrap_angle_rad(delta: float) -> float:
    return (delta + math.pi) % (2.0 * math.pi) - math.pi


def make_row(index: int, min_y: float) -> dict[str, float]:
    t = index / FPS
    phase = 2.0 * math.pi * index / SAMPLES
    # Смещаем стартовую фазу так, чтобы в первом кадре были видны лодка, островок и причал
    theta = phase - 0.55

    bx, bz = boat_xz(theta)
    # Осадка днища корпуса в воде ~0.22 ед. + мягкое покачивание на волне
    hull_draft = 0.22
    by = (-min_y - hull_draft) + 0.14 * math.sin(3.0 * phase) + 0.06 * math.cos(5.0 * phase)

    # Угловая скорость поворота для реалистичного крена и лёгкого заноса кормы
    eps = 1e-3
    h_cur = heading_rad_at(theta)
    h_prev = heading_rad_at(theta - eps)
    h_next = heading_rad_at(theta + eps)
    omega = wrap_angle_rad(h_next - h_prev) / (2.0 * eps)  # rad / rad(theta)

    # Ориентация аэроглиссера (порядок в рендере: Ry(yaw) @ Rz(pitch) @ Rx(roll))
    # При повороте направо (omega < 0) положительный roll наклоняет корпус внутрь виража (+Z)
    roll_deg = -7.5 * omega + 2.4 * math.sin(2.0 * phase + 0.4)
    yaw_deg = math.degrees(h_cur) - 3.5 * omega
    pitch_deg = 2.4 + 1.8 * math.cos(3.0 * phase) + 0.6 * math.sin(5.0 * phase)

    # Подвижный источник света: облетает всю сцену с изменением высоты для живых бликов
    light_angle = phase + 0.45
    light_x = 58.0 * math.cos(light_angle)
    light_y = 26.0 + 13.0 * math.sin(phase)
    light_z = 50.0 * math.sin(light_angle)

    # Плавное сопровождение камеры с 3/4 ракурса снаружи траектории (взгляд внутрь заводи)
    # Единичный вектор вперёд вдоль траектории и вектор наружу от центра заводи
    fx, fz = math.cos(h_cur), -math.sin(h_cur)
    r_len = math.hypot(bx, bz)
    ox, oz = bx / r_len, bz / r_len

    # Камера мягко смещается между передним 3/4 и боковым 3/4 ракурсом
    cam_dist = 27.5 + 2.5 * math.sin(phase)
    alpha = 0.92 + 0.36 * math.cos(phase)  # угол от радиального направления к носу
    # Ортогонализуем (ox, oz) относительно (fx, fz), чтобы вектор всегда смотрел наружу
    dot_of = ox * fx + oz * fz
    nx, nz = ox - dot_of * fx, oz - dot_of * fz
    n_len = max(math.hypot(nx, nz), 1e-6)
    nx, nz = nx / n_len, nz / n_len

    dir_x = math.cos(alpha) * nx + math.sin(alpha) * fx
    dir_z = math.cos(alpha) * nz + math.sin(alpha) * fz
    obs_x = bx + cam_dist * dir_x
    obs_y = 11.4 + 2.4 * math.sin(phase + 0.6)
    obs_z = bz + cam_dist * dir_z

    # Точка прицеливания: 84% центр лодки + 16% центр заводи для выразительной композиции
    target_x = 0.84 * bx
    target_y = 0.84 * by + 0.75
    target_z = 0.84 * bz

    dx = target_x - obs_x
    dy = target_y - obs_y
    dz = target_z - obs_z
    look_yaw_deg = math.degrees(math.atan2(dx, dz))
    look_pitch_deg = math.degrees(math.atan2(dy, math.hypot(dx, dz)))
    look_roll_deg = 1.5 * math.sin(phase)

    values = (
        t,
        bx,
        by,
        bz,
        roll_deg,
        yaw_deg,
        pitch_deg,
        light_x,
        light_y,
        light_z,
        obs_x,
        obs_y,
        obs_z,
        look_yaw_deg,
        look_pitch_deg,
        look_roll_deg,
    )
    return {field: round(val, 4) for field, val in zip(FIELDS, values)}


def main() -> None:
    min_y, max_y = airboat_vertical_bounds()
    rows = [make_row(i, min_y) for i in range(SAMPLES)]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    cam_dists = [
        math.hypot(r["observer_x"] - r["center_x"], r["observer_z"] - r["center_z"])
        for r in rows
    ]
    cam_radii = [math.hypot(r["observer_x"], r["observer_z"]) for r in rows]
    print(
        f"Создан {OUT_CSV.name}: {SAMPLES} отсчётов, {FPS} кадр/с (Δt={1/FPS:.4f} с)\n"
        f"  airboat Y-bounds: [{min_y:.3f}, {max_y:.3f}]\n"
        f"  дистанция камеры до лодки (XZ): {min(cam_dists):.1f}..{max(cam_dists):.1f}\n"
        f"  удаление камеры от центра (XZ): {min(cam_radii):.1f}..{max(cam_radii):.1f}"
    )


if __name__ == "__main__":
    main()
