/* Быстрый программный растеризатор треугольников с отсечением Сазерленда–Ходжмана
 * по ближней плоскости (z = near) и Z-буфером по обратной глубине (1/z).
 * Используется из main.py через ctypes (с полным аналогом на NumPy как fallback).
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    double x, y, z;
} Vec3;

static int clip_near_plane(const Vec3 in_tri[3], double near_z, Vec3 out_poly[6]) {
    int out_count = 0;
    for (int i = 0; i < 3; ++i) {
        Vec3 a = in_tri[(i + 2) % 3];
        Vec3 b = in_tri[i];
        int vis_a = (a.z >= near_z);
        int vis_b = (b.z >= near_z);
        if (vis_a != vis_b) {
            double denom = b.z - a.z;
            if (fabs(denom) > 1e-12) {
                double t = (near_z - a.z) / denom;
                Vec3 p;
                p.x = a.x + t * (b.x - a.x);
                p.y = a.y + t * (b.y - a.y);
                p.z = near_z;
                out_poly[out_count++] = p;
            }
        }
        if (vis_b) {
            out_poly[out_count++] = b;
        }
    }
    return out_count;
}

static inline void rasterize_single(
    uint8_t *rgb,
    float *zbuf,
    int width,
    int height,
    double focal,
    double cx,
    double cy,
    Vec3 a,
    Vec3 b,
    Vec3 c,
    uint8_t r,
    uint8_t g,
    uint8_t bl
) {
    double inv_az = 1.0 / a.z;
    double inv_bz = 1.0 / b.z;
    double inv_cz = 1.0 / c.z;

    double ax = cx + focal * a.x * inv_az;
    double ay = cy - focal * a.y * inv_az;
    double bx = cx + focal * b.x * inv_bz;
    double by = cy - focal * b.y * inv_bz;
    double cxp = cx + focal * c.x * inv_cz;
    double cyp = cy - focal * c.y * inv_cz;

    double min_xf = ax;
    if (bx < min_xf) min_xf = bx;
    if (cxp < min_xf) min_xf = cxp;
    double max_xf = ax;
    if (bx > max_xf) max_xf = bx;
    if (cxp > max_xf) max_xf = cxp;

    double min_yf = ay;
    if (by < min_yf) min_yf = by;
    if (cyp < min_yf) min_yf = cyp;
    double max_yf = ay;
    if (by > max_yf) max_yf = by;
    if (cyp > max_yf) max_yf = cyp;

    int min_x = (int)floor(min_xf);
    int max_x = (int)ceil(max_xf);
    int min_y = (int)floor(min_yf);
    int max_y = (int)ceil(max_yf);

    if (min_x < 0) min_x = 0;
    if (max_x >= width) max_x = width - 1;
    if (min_y < 0) min_y = 0;
    if (max_y >= height) max_y = height - 1;
    if (min_x > max_x || min_y > max_y) {
        return;
    }

    double area = (bx - ax) * (cyp - ay) - (by - ay) * (cxp - ax);
    if (fabs(area) < 1e-6) {
        return;
    }
    double inv_area = 1.0 / area;

    /* Инкрементальное вычисление барицентрических координат по строкам */
    double dw1_dx = (cyp - ay) * inv_area;
    double dw1_dy = -(cxp - ax) * inv_area;
    double dw2_dx = -(by - ay) * inv_area;
    double dw2_dy = (bx - ax) * inv_area;

    double px0 = (double)min_x + 0.5;
    double py0 = (double)min_y + 0.5;
    double w1_row = ((px0 - ax) * (cyp - ay) - (py0 - ay) * (cxp - ax)) * inv_area;
    double w2_row = ((bx - ax) * (py0 - ay) - (by - ay) * (px0 - ax)) * inv_area;

    for (int y = min_y; y <= max_y; ++y) {
        double w1 = w1_row;
        double w2 = w2_row;
        int row_off = y * width;
        for (int x = min_x; x <= max_x; ++x) {
            double w0 = 1.0 - w1 - w2;
            if (w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6) {
                float inv_z = (float)(w0 * inv_az + w1 * inv_bz + w2 * inv_cz);
                int idx = row_off + x;
                if (inv_z > zbuf[idx] + 1e-7f) {
                    zbuf[idx] = inv_z;
                    int p3 = idx * 3;
                    rgb[p3] = r;
                    rgb[p3 + 1] = g;
                    rgb[p3 + 2] = bl;
                }
            }
            w1 += dw1_dx;
            w2 += dw2_dx;
        }
        w1_row += dw1_dy;
        w2_row += dw2_dy;
    }
}

void rasterize_mesh(
    uint8_t *rgb,
    float *zbuf,
    int width,
    int height,
    double focal,
    double cx,
    double cy,
    double near_z,
    const double *cam_tris, /* N * 9 doubles */
    const uint8_t *colors,  /* N * 3 uint8 */
    int n_tris
) {
    Vec3 poly[6];
    for (int i = 0; i < n_tris; ++i) {
        const double *t = cam_tris + (size_t)i * 9;
        double z0 = t[2], z1 = t[5], z2 = t[8];
        if (z0 < near_z && z1 < near_z && z2 < near_z) {
            continue;
        }
        uint8_t r = colors[i * 3];
        uint8_t g = colors[i * 3 + 1];
        uint8_t b = colors[i * 3 + 2];

        Vec3 v0 = {t[0], t[1], z0};
        Vec3 v1 = {t[3], t[4], z1};
        Vec3 v2 = {t[6], t[7], z2};

        if (z0 >= near_z && z1 >= near_z && z2 >= near_z) {
            rasterize_single(rgb, zbuf, width, height, focal, cx, cy, v0, v1, v2, r, g, b);
        } else {
            Vec3 tri[3] = {v0, v1, v2};
            int n_poly = clip_near_plane(tri, near_z, poly);
            for (int j = 1; j < n_poly - 1; ++j) {
                rasterize_single(rgb, zbuf, width, height, focal, cx, cy,
                                 poly[0], poly[j], poly[j + 1], r, g, b);
            }
        }
    }
}
