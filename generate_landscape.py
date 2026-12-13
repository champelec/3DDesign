"""Процедурная генерация ландшафта речной заводи для аэроглиссера airboat.obj.

Создаёт файлы landscape.obj и landscape.mtl в системе координат Y-вверх,
строго согласованной с масштабом airboat.obj (16.23 x 4.80 x 5.68 ед.).
Уровень водной поверхности: y = 0.0.
"""

from __future__ import annotations

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_OBJ = HERE / "landscape.obj"
OUT_MTL = HERE / "landscape.mtl"

# Палитра материалов ландшафта (RGB 0..255)
PALETTE = {
    "water": (38, 118, 150),
    "water_deep": (26, 94, 128),
    "water_shallow": (62, 146, 164),
    "sand": (198, 178, 134),
    "mud": (132, 112, 82),
    "grass": (74, 128, 68),
    "grass_dark": (54, 102, 54),
    "hill": (62, 106, 62),
    "wood": (132, 88, 52),
    "wood_dark": (86, 56, 34),
    "wood_light": (168, 122, 78),
    "roof": (152, 66, 48),
    "window": (246, 218, 132),
    "lantern": (252, 228, 142),
    "leaf": (62, 122, 66),
    "leaf_dark": (42, 88, 52),
    "reed": (108, 138, 64),
    "cattail": (94, 58, 34),
    "rock": (134, 136, 132),
    "rock_dark": (96, 100, 98),
    "buoy_red": (208, 62, 52),
    "buoy_white": (236, 236, 232),
}


class MeshBuilder:
    """Сборщик треугольной сетки с группировкой по материалам."""

    def __init__(self) -> None:
        self.vertices: list[tuple[float, float, float]] = []
        self.faces: list[tuple[str, tuple[int, int, int]]] = []

    def add_vertex(self, x: float, y: float, z: float) -> int:
        self.vertices.append((x, y, z))
        return len(self.vertices)  # 1-based OBJ index

    def add_tri(self, i0: int, i1: int, i2: int, material: str) -> None:
        self.faces.append((material, (i0, i1, i2)))

    def add_poly(self, points: list[tuple[float, float, float]], material: str) -> None:
        start = len(self.vertices) + 1
        self.vertices.extend(points)
        for k in range(1, len(points) - 1):
            self.faces.append((material, (start, start + k, start + k + 1)))

    def add_box(
        self,
        cx: float,
        cy: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
        material: str,
        yaw_deg: float = 0.0,
    ) -> None:
        hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
        local = [
            (-hx, -hy, -hz),
            (hx, -hy, -hz),
            (hx, -hy, hz),
            (-hx, -hy, hz),
            (-hx, hy, -hz),
            (hx, hy, -hz),
            (hx, hy, hz),
            (-hx, hy, hz),
        ]
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        pts = [
            (cx + x * c + z * s, cy + y, cz - x * s + z * c)
            for (x, y, z) in local
        ]
        quads = [
            (0, 3, 2, 1),  # bottom
            (4, 5, 6, 7),  # top
            (0, 1, 5, 4),  # -z
            (1, 2, 6, 5),  # +x
            (2, 3, 7, 6),  # +z
            (3, 0, 4, 7),  # -x
        ]
        for q in quads:
            self.add_poly([pts[i] for i in q], material)

    def add_cylinder(
        self,
        cx: float,
        y_bottom: float,
        cz: float,
        r_bottom: float,
        height: float,
        material: str,
        sides: int = 10,
        r_top: float | None = None,
        cap_top: bool = True,
    ) -> None:
        rt = r_bottom if r_top is None else r_top
        bot_ids = []
        top_ids = []
        for k in range(sides):
            ang = 2.0 * math.pi * k / sides
            ca, sa = math.cos(ang), math.sin(ang)
            bot_ids.append(self.add_vertex(cx + r_bottom * ca, y_bottom, cz + r_bottom * sa))
            top_ids.append(self.add_vertex(cx + rt * ca, y_bottom + height, cz + rt * sa))
        for k in range(sides):
            kn = (k + 1) % sides
            self.add_tri(bot_ids[k], bot_ids[kn], top_ids[kn], material)
            self.add_tri(bot_ids[k], top_ids[kn], top_ids[k], material)
        if cap_top and rt > 1e-6:
            center_top = self.add_vertex(cx, y_bottom + height, cz)
            for k in range(sides):
                kn = (k + 1) % sides
                self.add_tri(center_top, top_ids[kn], top_ids[k], material)

    def add_cone(
        self,
        cx: float,
        y_bottom: float,
        cz: float,
        radius: float,
        height: float,
        material: str,
        sides: int = 9,
    ) -> None:
        base_ids = []
        for k in range(sides):
            ang = 2.0 * math.pi * k / sides
            base_ids.append(
                self.add_vertex(cx + radius * math.cos(ang), y_bottom, cz + radius * math.sin(ang))
            )
        apex = self.add_vertex(cx, y_bottom + height, cz)
        for k in range(sides):
            kn = (k + 1) % sides
            self.add_tri(base_ids[k], base_ids[kn], apex, material)

    def add_rock(
        self,
        cx: float,
        cy: float,
        cz: float,
        rx: float,
        ry: float,
        rz: float,
        material: str,
        seed: float = 0.0,
    ) -> None:
        """Низкополигональный валун (искажённый октаэдр/призма)."""
        sides = 7
        ring_low = []
        ring_mid = []
        for k in range(sides):
            ang = 2.0 * math.pi * k / sides + seed
            wob = 0.82 + 0.30 * math.sin(k * 2.3 + seed * 3.1)
            ca, sa = math.cos(ang), math.sin(ang)
            ring_low.append(self.add_vertex(cx + rx * wob * ca, cy - 0.35 * ry, cz + rz * wob * sa))
            wob2 = 0.68 + 0.22 * math.cos(k * 1.9 + seed * 2.1)
            ring_mid.append(
                self.add_vertex(
                    cx + rx * wob2 * ca,
                    cy + ry * (0.55 + 0.18 * math.sin(k + seed)),
                    cz + rz * wob2 * sa,
                )
            )
        top = self.add_vertex(cx + 0.1 * rx * math.cos(seed), cy + ry, cz + 0.1 * rz * math.sin(seed))
        for k in range(sides):
            kn = (k + 1) % sides
            self.add_tri(ring_low[k], ring_low[kn], ring_mid[kn], material)
            self.add_tri(ring_low[k], ring_mid[kn], ring_mid[k], material)
            self.add_tri(ring_mid[k], ring_mid[kn], top, material)


def lagoon_shore_radius(angle: float) -> tuple[float, float]:
    """Органический контур береговой линии заводи (заведомо снаружи траектории 28x20)."""
    mod = (
        1.0
        + 0.09 * math.sin(2.0 * angle + 0.5)
        + 0.06 * math.cos(3.0 * angle - 0.8)
        + 0.04 * math.sin(5.0 * angle + 1.1)
    )
    # Гарантируем широкий водный канал: минимум ~43 по X и ~33 по Z
    return 47.0 * mod, 37.0 * mod


def build_water(mesh: MeshBuilder) -> None:
    """Сетка водной поверхности с мягкой органической рябью для живых солнечных бликов."""
    nx, nz = 38, 30
    x_min, x_max = -88.0, 88.0
    z_min, z_max = -72.0, 72.0

    grid: list[list[int]] = []
    for iz in range(nz + 1):
        row_ids = []
        z = z_min + (z_max - z_min) * iz / nz
        for ix in range(nx + 1):
            x = x_min + (x_max - x_min) * ix / nx
            # Органическая лёгкая рябь (±0.09 ед.), дающая плавные переливы и блики без блочности
            ripple = (
                0.055 * math.sin(0.24 * x + 0.18 * z)
                + 0.035 * math.cos(0.17 * x - 0.29 * z)
            )
            vid = mesh.add_vertex(x, ripple, z)
            row_ids.append(vid)
        grid.append(row_ids)

    for iz in range(nz):
        for ix in range(nx):
            a = grid[iz][ix]
            b = grid[iz][ix + 1]
            c = grid[iz + 1][ix + 1]
            d = grid[iz + 1][ix]
            if (ix + iz) % 2 == 0:
                mesh.add_tri(a, c, b, "water")
                mesh.add_tri(a, d, c, "water")
            else:
                mesh.add_tri(a, d, b, "water")
                mesh.add_tri(b, d, c, "water")


def build_banks(mesh: MeshBuilder) -> None:
    """Берега заводи: подводный склон -> песчаная кромка -> луговой берег -> холмы."""
    seg = 44
    # Кольца: (множитель радиуса, базовая высота, амплитуда холмов, материал кольца наружу)
    rings_spec = [
        (0.90, -1.6, 0.0, "mud"),
        (1.00, 0.35, 0.2, "sand"),
        (1.16, 1.55, 0.65, "grass"),
        (1.48, 3.2, 1.8, "grass_dark"),
        (2.10, 6.2, 4.2, "hill"),
        (2.85, 9.5, 5.5, "hill"),
    ]
    ring_ids: list[list[int]] = []
    for r_mult, base_y, hill_amp, _ in rings_spec:
        ids = []
        for k in range(seg):
            ang = 2.0 * math.pi * k / seg
            rx, rz = lagoon_shore_radius(ang)
            x = rx * r_mult * math.cos(ang)
            z = rz * r_mult * math.sin(ang)
            # Делаем ровную площадку под причал в секторе z < 0, x ~ 14..32 (ang ~ -1.1..-0.65)
            dock_flat = math.exp(-(((x - 22.0) / 14.0) ** 2 + ((z + 36.0) / 12.0) ** 2))
            undulation = hill_amp * (
                0.55 * math.sin(3.0 * ang + 0.4)
                + 0.45 * math.cos(5.0 * ang - 1.2)
                + 0.35
            )
            y = base_y + undulation * (1.0 - 0.85 * dock_flat)
            if r_mult >= 1.15 and dock_flat > 0.35:
                y = min(y, 1.9 + (r_mult - 1.15) * 2.4)
            ids.append(mesh.add_vertex(x, y, z))
        ring_ids.append(ids)

    for r in range(len(rings_spec) - 1):
        mat = rings_spec[r][3]
        inner = ring_ids[r]
        outer = ring_ids[r + 1]
        for k in range(seg):
            kn = (k + 1) % seg
            # Выравниваем цвета береговой полосы
            tri_mat = mat
            if r == 1 and k % 3 == 0:
                tri_mat = "sand"
            mesh.add_tri(inner[k], outer[k], outer[kn], tri_mat)
            mesh.add_tri(inner[k], outer[kn], inner[kn], tri_mat)


def build_central_islet(mesh: MeshBuilder) -> None:
    """Центральный живописный островок, вокруг которого скользит аэроглиссер."""
    seg = 16
    cx, cz = 0.0, 0.0
    # Кольца островка: подводное основание -> песчаная отмель -> травяная шапка
    rings = [
        (9.2, 7.6, -1.4, "sand"),
        (7.4, 6.2, 0.45, "sand"),
        (5.4, 4.5, 1.55, "grass"),
        (2.8, 2.3, 2.35, "grass_dark"),
    ]
    ring_ids: list[list[int]] = []
    for rx, rz, y_val, _ in rings:
        ids = []
        for k in range(seg):
            ang = 2.0 * math.pi * k / seg
            wob = 1.0 + 0.12 * math.sin(3.0 * ang + 0.7) + 0.07 * math.cos(2.0 * ang - 0.4)
            x = cx + rx * wob * math.cos(ang)
            z = cz + rz * wob * math.sin(ang)
            y = y_val + 0.18 * math.sin(2.0 * ang)
            ids.append(mesh.add_vertex(x, y, z))
        ring_ids.append(ids)

    for r in range(len(rings) - 1):
        mat = rings[r][3]
        inner = ring_ids[r + 1]
        outer = ring_ids[r]
        for k in range(seg):
            kn = (k + 1) % seg
            mesh.add_tri(outer[k], inner[k], inner[kn], mat)
            mesh.add_tri(outer[k], inner[kn], outer[kn], mat)

    top_center = mesh.add_vertex(cx, 2.65, cz)
    top_ring = ring_ids[-1]
    for k in range(seg):
        kn = (k + 1) % seg
        mesh.add_tri(top_ring[k], top_center, top_ring[kn], "grass")

    # Деревья, валуны и камыши на островке
    add_bayou_tree(mesh, -1.6, 2.1, -0.8, scale=1.25)
    add_bayou_tree(mesh, 2.4, 1.7, 1.1, scale=0.95)
    mesh.add_rock(3.8, 0.9, -2.1, 1.6, 1.1, 1.3, "rock", seed=0.4)
    mesh.add_rock(-4.3, 0.7, 2.4, 1.4, 0.95, 1.2, "rock_dark", seed=1.9)
    mesh.add_rock(0.6, 1.5, -3.4, 1.1, 0.8, 1.0, "rock", seed=2.8)

    for rx, rz in [(-6.3, -2.5), (-5.8, -3.6), (5.9, 2.2), (6.4, 1.0), (1.2, 5.1), (-2.1, -4.8)]:
        add_reed_cluster(mesh, rx, 0.0, rz, scale=1.0)


def add_bayou_tree(mesh: MeshBuilder, x: float, y_base: float, z: float, scale: float = 1.0) -> None:
    """Низкополигональное дерево (кипарис / сосна заводи): ствол и 3 яруса кроны."""
    mesh.add_cylinder(x, y_base - 0.4, z, 0.55 * scale, 3.6 * scale, "wood_dark", sides=7, r_top=0.35 * scale)
    mesh.add_cone(x, y_base + 2.2 * scale, z, 3.1 * scale, 5.2 * scale, "leaf_dark", sides=8)
    mesh.add_cone(x, y_base + 4.8 * scale, z, 2.5 * scale, 4.6 * scale, "leaf", sides=8)
    mesh.add_cone(x, y_base + 7.2 * scale, z, 1.7 * scale, 3.8 * scale, "leaf_dark", sides=7)


def add_reed_cluster(mesh: MeshBuilder, x: float, y_base: float, z: float, scale: float = 1.0) -> None:
    """Куст прибрежного камыша и рогоза."""
    offsets = [
        (0.0, 0.0, 2.6, True),
        (0.55, 0.35, 2.2, False),
        (-0.5, 0.45, 2.4, True),
        (0.3, -0.55, 2.0, False),
        (-0.45, -0.35, 2.3, False),
    ]
    for dx, dz, h, has_head in offsets:
        sx, sz = x + dx * scale, z + dz * scale
        mesh.add_cone(sx, y_base - 0.2, sz, 0.18 * scale, h * scale, "reed", sides=4)
        if has_head:
            mesh.add_cylinder(
                sx, y_base + (h - 0.7) * scale, sz, 0.14 * scale, 0.55 * scale, "cattail", sides=5
            )


def build_dock_and_boathouse(mesh: MeshBuilder) -> None:
    """Деревянный причал на сваях и лодочный домик у северного берега заводи."""
    # Размещаем у северного берега (z ~ -31..-42, x ~ 14..30) — вне траектории лодки (z >= -20)
    dock_x = 18.0
    dock_z_start = -40.0
    dock_z_end = -28.0
    deck_y = 1.55

    # Несущие сваи причала
    for px in (dock_x - 3.6, dock_x + 3.6):
        for pz in (-38.5, -35.0, -31.5, -28.6):
            mesh.add_cylinder(px, -1.6, pz, 0.36, 4.1, "wood_dark", sides=8)

    # Продольные балки и настил из досок
    mesh.add_box(dock_x - 3.0, deck_y - 0.3, -34.0, 0.5, 0.45, 11.8, "wood_dark")
    mesh.add_box(dock_x + 3.0, deck_y - 0.3, -34.0, 0.5, 0.45, 11.8, "wood_dark")
    for idx in range(9):
        pz = dock_z_start + 1.0 + idx * 1.32
        mat = "wood_light" if idx % 2 == 0 else "wood"
        mesh.add_box(dock_x, deck_y, pz, 8.2, 0.26, 1.14, mat)

    # Т-образная оконечность причала с кнехтами и фонарным столбом
    mesh.add_box(dock_x, deck_y, dock_z_end + 0.4, 11.5, 0.28, 2.4, "wood_light")
    for px in (dock_x - 5.2, dock_x + 5.2):
        mesh.add_cylinder(px, -1.6, dock_z_end + 0.8, 0.38, 4.5, "wood_dark", sides=8)

    # Причальный фонарь
    lx, lz = dock_x - 4.8, dock_z_end + 0.8
    mesh.add_cylinder(lx, deck_y, lz, 0.22, 4.6, "wood_dark", sides=6)
    mesh.add_box(lx, deck_y + 4.85, lz, 0.95, 0.95, 0.95, "lantern")
    mesh.add_cone(lx, deck_y + 5.32, lz, 0.88, 0.65, "roof", sides=4)

    # Лодочный домик на берегу рядом с причалом
    hx, hy, hz = dock_x + 1.5, 1.65, -44.5
    # Основной сруб
    mesh.add_box(hx, hy + 2.8, hz, 11.0, 5.6, 8.4, "wood")
    # Светящиеся окна на фасаде к воде (+z)
    mesh.add_box(hx - 2.6, hy + 3.2, hz + 4.28, 2.2, 1.8, 0.2, "window")
    mesh.add_box(hx + 2.6, hy + 3.2, hz + 4.28, 2.2, 1.8, 0.2, "window")
    # Дверь
    mesh.add_box(hx, hy + 1.9, hz + 4.26, 2.0, 3.6, 0.2, "wood_dark")
    # Двускатная крыша (призма из 2 скатов и 2 фронтонов)
    roof_y0 = hy + 5.5
    roof_peak = hy + 9.2
    rx0, rx1 = hx - 6.4, hx + 6.4
    rz0, rz1 = hz - 5.1, hz + 5.1
    # Передний и задний скаты
    mesh.add_poly([(rx0, roof_y0, rz1), (rx1, roof_y0, rz1), (rx1, roof_peak, hz), (rx0, roof_peak, hz)], "roof")
    mesh.add_poly([(rx1, roof_y0, rz0), (rx0, roof_y0, rz0), (rx0, roof_peak, hz), (rx1, roof_peak, hz)], "roof")
    # Фронтоны
    mesh.add_poly([(rx0, roof_y0, rz0), (rx0, roof_y0, rz1), (rx0, roof_peak, hz)], "wood_light")
    mesh.add_poly([(rx1, roof_y0, rz1), (rx1, roof_y0, rz0), (rx1, roof_peak, hz)], "wood_light")
    # Печная труба
    mesh.add_box(hx + 3.4, roof_peak - 0.3, hz - 1.6, 1.2, 3.2, 1.2, "rock_dark")


def build_channel_buoys(mesh: MeshBuilder) -> None:
    """Навигационные буи на воде, задающие масштаб и ориентиры на трассе."""
    buoys = [
        (-28.0, -24.0),
        (33.0, 18.0),
        (-35.0, 16.0),
    ]
    for bx, bz in buoys:
        mesh.add_cylinder(bx, -0.5, bz, 1.15, 1.2, "buoy_red", sides=8, r_top=0.95)
        mesh.add_cylinder(bx, 0.7, bz, 0.72, 1.4, "buoy_white", sides=8, r_top=0.52)
        mesh.add_cone(bx, 2.1, bz, 0.56, 1.1, "buoy_red", sides=8)
        mesh.add_box(bx, 3.3, bz, 0.42, 0.42, 0.42, "lantern")


def build_shore_environment(mesh: MeshBuilder) -> None:
    """Деревья, валуны и камыши по периметру берегов заводи."""
    tree_specs = [
        # (angle_deg, radius_mult, scale)
        (12, 1.18, 1.25),
        (32, 1.28, 1.40),
        (55, 1.20, 1.15),
        (78, 1.32, 1.35),
        (108, 1.22, 1.20),
        (134, 1.16, 1.35),
        (158, 1.28, 1.15),
        (182, 1.20, 1.45),
        (206, 1.26, 1.25),
        (228, 1.18, 1.30),
        (252, 1.30, 1.15),
        (322, 1.24, 1.35),
        (344, 1.22, 1.10),
        # Задний план (более крупные деревья на склонах)
        (45, 1.58, 1.75),
        (120, 1.62, 1.85),
        (195, 1.56, 1.70),
        (240, 1.60, 1.65),
        (332, 1.55, 1.75),
    ]
    for ang_deg, r_mult, scale in tree_specs:
        ang = math.radians(ang_deg)
        rx, rz = lagoon_shore_radius(ang)
        x = rx * r_mult * math.cos(ang)
        z = rz * r_mult * math.sin(ang)
        y_base = 1.1 + (r_mult - 1.15) * 4.2
        add_bayou_tree(mesh, x, y_base, z, scale=scale)

    # Береговые валуны и камыши
    rock_angles = [22, 68, 118, 168, 218, 265, 336]
    for idx, ang_deg in enumerate(rock_angles):
        ang = math.radians(ang_deg)
        rx, rz = lagoon_shore_radius(ang)
        x = rx * 1.04 * math.cos(ang)
        z = rz * 1.04 * math.sin(ang)
        mat = "rock" if idx % 2 == 0 else "rock_dark"
        mesh.add_rock(x, 0.65, z, 2.2 + 0.3 * (idx % 3), 1.5, 1.9, mat, seed=idx * 1.3)

    reed_angles = [8, 42, 88, 146, 192, 236, 315, 352]
    for ang_deg in reed_angles:
        ang = math.radians(ang_deg)
        rx, rz = lagoon_shore_radius(ang)
        x = rx * 0.98 * math.cos(ang)
        z = rz * 0.98 * math.sin(ang)
        add_reed_cluster(mesh, x, 0.0, z, scale=1.25)


def write_outputs(mesh: MeshBuilder) -> None:
    with OUT_OBJ.open("w", encoding="utf-8") as f:
        f.write("# Bayou river lagoon landscape for airboat.obj\n")
        f.write(f"mtllib {OUT_MTL.name}\n")
        for vx, vy, vz in mesh.vertices:
            f.write(f"v {vx:.5f} {vy:.5f} {vz:.5f}\n")
        last_mat = None
        for mat, (a, b, c) in mesh.faces:
            if mat != last_mat:
                f.write(f"usemtl {mat}\n")
                last_mat = mat
            f.write(f"f {a} {b} {c}\n")

    with OUT_MTL.open("w", encoding="utf-8") as f:
        f.write("# Materials for bayou river lagoon landscape\n")
        for name, (r, g, b) in PALETTE.items():
            ks = 0.45 if name.startswith("water") else 0.06
            ns = 48 if name.startswith("water") else 8
            f.write(
                f"newmtl {name}\n"
                f"Ka 0.15 0.15 0.15\n"
                f"Kd {r / 255:.4f} {g / 255:.4f} {b / 255:.4f}\n"
                f"Ks {ks:.2f} {ks:.2f} {ks:.2f}\n"
                f"Ns {ns}\n\n"
            )


def main() -> None:
    mesh = MeshBuilder()
    build_water(mesh)
    build_banks(mesh)
    build_central_islet(mesh)
    build_dock_and_boathouse(mesh)
    build_channel_buoys(mesh)
    build_shore_environment(mesh)
    write_outputs(mesh)
    print(
        f"Создан {OUT_OBJ.name}: {len(mesh.vertices)} вершин, "
        f"{len(mesh.faces)} треугольников, {len(PALETTE)} материалов."
    )


if __name__ == "__main__":
    main()
