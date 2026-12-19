"""Arc-support LS extraction, grouping, pairing and clustering.

Port of generateEllipseCandidates.cpp (mexFunction + LSD + grouping).
Lines: (N, 8) = x1, y1, x2, y2, dx, dy, length, polarity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.linalg import eig

NOTDEF = -1024.0
NOTUSED = 0
USED = 1
NOTDEF_POL = 0
SAME_POL = 1
OPP_POL = -1

M_PI = math.pi
M_2_PI = 2.0 * math.pi
M_3_2_PI = 4.71238898038
M_1_2_PI = 1.57079632679489661923
M_1_8_PI = 0.392699081
M_3_8_PI = 1.178097245
M_5_8_PI = 1.963495408
M_7_8_PI = 2.748893572
M_4_9_PI = 1.396263401595464
RELATIVE_ERROR_FACTOR = 100.0
SQRT2_2 = 0.707106781186548
EPS_FIT = 2.2204460492503131e-14
TABSIZE = 100000
_INV = np.zeros(TABSIZE, dtype=np.float64)


@dataclass
class Rect:
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 0.0
    y2: float = 0.0
    width: float = 0.0
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    polarity: int = 0
    prec: float = 0.0
    p: float = 0.0

    def copy(self):
        return Rect(**self.__dict__)


def double_equal(a, b):
    if a == b:
        return True
    abs_diff = abs(a - b)
    aa, bb = abs(a), abs(b)
    abs_max = aa if aa > bb else bb
    min_val = 2.2250738585072014e-308
    if abs_max < min_val * RELATIVE_ERROR_FACTOR:
        abs_max = min_val * RELATIVE_ERROR_FACTOR
    return abs_diff <= abs_max * 2.220446049250313e-16 * RELATIVE_ERROR_FACTOR


def angle_diff(a, b):
    d = a - b
    while d <= -M_PI:
        d += M_2_PI
    while d > M_PI:
        d -= M_2_PI
    return abs(d)


def angle_diff_signed(a, b):
    d = a - b
    while d <= -M_PI:
        d += M_2_PI
    while d > M_PI:
        d -= M_2_PI
    return d


def dist(x1, y1, x2, y2):
    return math.hypot(x1 - x2, y1 - y2)


def isaligned(x, y, angles, theta, prec):
    h, w = angles.shape
    if x < 0 or y < 0 or x >= w or y >= h:
        return False
    a = angles[y, x]
    if a == NOTDEF:
        return False
    theta = theta - a
    if theta < 0.0:
        theta = -theta
    if theta > M_3_2_PI:
        theta = M_2_PI - theta
        if theta < 0.0:
            theta = -theta
    return theta <= prec


def log_gamma_lanczos(x):
    q = (75122.6331530, 80916.6278952, 36308.2951477, 8687.24529705,
         1168.92649479, 83.8676043424, 2.50662827511)
    a = (x + 0.5) * math.log(x + 5.5) - (x + 5.5)
    b = 0.0
    for n in range(7):
        a -= math.log(x + n)
        b += q[n] * (x ** n)
    return a + math.log(b)


def log_gamma_windschitl(x):
    return (0.918938533204673 + (x - 0.5) * math.log(x) - x
            + 0.5 * x * math.log(x * math.sinh(1.0 / x) + 1.0 / (810.0 * x ** 6)))


def log_gamma(x):
    return log_gamma_windschitl(x) if x > 15.0 else log_gamma_lanczos(x)


def nfa(n, k, p, log_nt):
    if n < 0 or k < 0 or k > n or p <= 0.0 or p >= 1.0:
        return -log_nt
    if n == 0 or k == 0:
        return -log_nt
    if n == k:
        return -log_nt - n * math.log10(p)
    p_term = p / (1.0 - p)
    log1term = (log_gamma(n + 1.0) - log_gamma(k + 1.0) - log_gamma(n - k + 1.0)
                + k * math.log(p) + (n - k) * math.log(1.0 - p))
    term = math.exp(log1term)
    if double_equal(term, 0.0):
        if k > n * p:
            return -log1term / math.log(10.0) - log_nt
        return -log_nt
    bin_tail = term
    tolerance = 0.1
    for i in range(k + 1, n + 1):
        if i < TABSIZE:
            if _INV[i] == 0.0:
                _INV[i] = 1.0 / i
            inv_i = _INV[i]
        else:
            inv_i = 1.0 / i
        bin_term = (n - i + 1) * inv_i
        mult_term = bin_term * p_term
        term *= mult_term
        bin_tail += term
        if bin_term < 1.0:
            err = term * ((1.0 - mult_term ** (n - i + 1)) / (1.0 - mult_term) - 1.0)
            if err < tolerance * abs(-math.log10(bin_tail) - log_nt) * bin_tail:
                break
    return -math.log10(bin_tail) - log_nt


def _inter_low(x, x1, y1, x2, y2):
    if double_equal(x1, x2) and y1 < y2:
        return y1
    if double_equal(x1, x2) and y1 > y2:
        return y2
    return y1 + (x - x1) * (y2 - y1) / (x2 - x1)


def _inter_hi(x, x1, y1, x2, y2):
    if double_equal(x1, x2) and y1 < y2:
        return y2
    if double_equal(x1, x2) and y1 > y2:
        return y1
    return y1 + (x - x1) * (y2 - y1) / (x2 - x1)


def iter_rect_pixels(rec: Rect):
    vx = [0.0] * 4
    vy = [0.0] * 4
    vx[0] = rec.x1 - rec.dy * rec.width / 2.0
    vy[0] = rec.y1 + rec.dx * rec.width / 2.0
    vx[1] = rec.x2 - rec.dy * rec.width / 2.0
    vy[1] = rec.y2 + rec.dx * rec.width / 2.0
    vx[2] = rec.x2 + rec.dy * rec.width / 2.0
    vy[2] = rec.y2 - rec.dx * rec.width / 2.0
    vx[3] = rec.x1 + rec.dy * rec.width / 2.0
    vy[3] = rec.y1 - rec.dx * rec.width / 2.0
    if rec.x1 < rec.x2 and rec.y1 <= rec.y2:
        offset = 0
    elif rec.x1 >= rec.x2 and rec.y1 < rec.y2:
        offset = 1
    elif rec.x1 > rec.x2 and rec.y1 >= rec.y2:
        offset = 2
    else:
        offset = 3
    ovx = [vx[(offset + n) % 4] for n in range(4)]
    ovy = [vy[(offset + n) % 4] for n in range(4)]
    x = int(math.ceil(ovx[0])) - 1
    y = int(math.ceil(ovy[0]))
    ys = ye = -1e300

    def _inc():
        nonlocal x, y, ys, ye
        if x <= ovx[2]:
            y += 1
        while y > ye and x <= ovx[2]:
            x += 1
            if x > ovx[2]:
                return
            if x < ovx[3]:
                ys = _inter_low(float(x), ovx[0], ovy[0], ovx[3], ovy[3])
            else:
                ys = _inter_low(float(x), ovx[3], ovy[3], ovx[2], ovy[2])
            if x < ovx[1]:
                ye = _inter_hi(float(x), ovx[0], ovy[0], ovx[1], ovy[1])
            else:
                ye = _inter_hi(float(x), ovx[1], ovy[1], ovx[2], ovy[2])
            y = int(math.ceil(ys))

    _inc()
    while x <= ovx[2]:
        yield x, y
        _inc()


def rect_nfa(rec: Rect, angles, log_nt):
    h, w = angles.shape
    pts = 0
    alg = 0
    for x, y in iter_rect_pixels(rec):
        if 0 <= x < w and 0 <= y < h:
            pts += 1
            if isaligned(x, y, angles, rec.theta, rec.prec):
                alg += 1
    return nfa(pts, alg, rec.p, log_nt)


def gaussian_sampler(image, scale, sigma_scale):
    in_h, in_w = image.shape
    out_w = int(math.ceil(in_w * scale))
    out_h = int(math.ceil(in_h * scale))
    sigma = sigma_scale / scale if scale < 1.0 else sigma_scale
    prec = 3.0
    h = int(math.ceil(sigma * math.sqrt(2.0 * prec * math.log(10.0))))
    n = 1 + 2 * h
    double_x_size = 2 * in_w
    double_y_size = 2 * in_h

    def kernel(sigma_, mean):
        xs = (np.arange(n, dtype=np.float64) - mean) / sigma_
        k = np.exp(-0.5 * xs * xs)
        s = k.sum()
        if s >= 0.0:
            k /= s
        return k

    aux = np.empty((in_h, out_w), dtype=np.float64)
    for x in range(out_w):
        xx = x / scale
        xc = int(math.floor(xx + 0.5))
        k = kernel(sigma, h + xx - xc)
        for i in range(n):
            j = xc - h + i
            while j < 0:
                j += double_x_size
            while j >= double_x_size:
                j -= double_x_size
            if j >= in_w:
                j = double_x_size - 1 - j
            if i == 0:
                acc = image[:, j] * k[i]
            else:
                acc = acc + image[:, j] * k[i]
        aux[:, x] = acc

    out = np.empty((out_h, out_w), dtype=np.float64)
    for y in range(out_h):
        yy = y / scale
        yc = int(math.floor(yy + 0.5))
        k = kernel(sigma, h + yy - yc)
        for i in range(n):
            j = yc - h + i
            while j < 0:
                j += double_y_size
            while j >= double_y_size:
                j -= double_y_size
            if j >= in_h:
                j = double_y_size - 1 - j
            if i == 0:
                acc = aux[j, :] * k[i]
            else:
                acc = acc + aux[j, :] * k[i]
        out[y, :] = acc
    return out


def ll_angle(image, threshold, n_bins=1024):
    n, p = image.shape
    g = np.full((n, p), NOTDEF, dtype=np.float64)
    modgrad = np.zeros((n, p), dtype=np.float64)
    com1 = image[1:, 1:] - image[:-1, :-1]
    com2 = image[:-1, 1:] - image[1:, :-1]
    gx = com1 + com2
    gy = com1 - com2
    norm = np.sqrt((gx * gx + gy * gy) / 4.0)
    modgrad[:-1, :-1] = norm
    defined = norm > threshold
    g[:-1, :-1][defined] = np.arctan2(gx[defined], -gy[defined])
    max_grad = float(norm.max()) if norm.size else 0.0
    if max_grad <= 0.0:
        return g, modgrad, []
    bins = [[] for _ in range(n_bins)]
    for x in range(p - 1):
        for y in range(n - 1):
            i = int(modgrad[y, x] * n_bins / max_grad)
            if i >= n_bins:
                i = n_bins - 1
            bins[i].append((x, y))
    ordered = []
    for i in range(n_bins - 1, -1, -1):
        ordered.extend(bins[i])
    return g, modgrad, ordered


LINE_NEIGHBORHOOD = 5.0
GRAD_THRESH = 3.0


def _seed_order(modgrad, valid, n_bins=1024):
    max_grad = float(modgrad.max()) if modgrad.size else 0.0
    if max_grad <= 0.0 or not np.any(valid):
        return []
    bin_idx = np.minimum(
        (modgrad * n_bins / max_grad).astype(np.int32), n_bins - 1
    )
    ys, xs = np.nonzero(valid)
    order = np.lexsort((ys, xs, -bin_idx[ys, xs]))
    return list(zip(xs[order].tolist(), ys[order].tolist()))


def ll_angle_from_fields(
        image, df, line_level, line_neighborhood=LINE_NEIGHBORHOOD,
        grad_thresh=GRAD_THRESH, n_bins=1024,
):
    """用 DeepLSD 场替换 ``ll_angle`` 的图像差分，供后续区域生长使用。

    Lu 的 LSD 不读 RGB，只读三样东西：切线角 ``angles``、梯度幅值 ``modgrad``、
    以及按幅值从高到低排好的种子。这里用距离场和方向场把这三样造出来。
    原图只用来给无向方向选定号，不再拿它做差分。

    参数:
        image: 灰度图，0–255 的 float64，形状 (H, W)。定号时的梯度在这张图上算。
        df: DeepLSD 距离场。像素到最近直线的距离，直线上接近 0，远处饱和到
            ``line_neighborhood``（默认 5）。
        line_level: DeepLSD 方向场。最近直线的无向方向，范围 [0, π]。
        line_neighborhood: 距离场的饱和值，与 DeepLSD 训练时的邻域一致。
        grad_thresh: 伪梯度低于该值的像素不参与生长。默认 3，即只保留 df ≤ 2。
        n_bins: 种子按幅值分桶的桶数，与 ``ll_angle`` 相同。

    返回:
        angles: 有向 level-line 角，无效处为 NOTDEF（-1024）。
        modgrad: 伪梯度幅值，越靠近预测直线越大。
        seeds: (x, y) 列表，只含有效像素，幅值从高到低。

    异常:
        ValueError: 场的高宽与图像不一致。
    """
    # 延迟导入：走原来的 mylsd 时不必安装 deeplsd。
    from deeplsd.utils.tensor import preprocess_angle

    df = np.asarray(df, dtype=np.float64)
    line_level = np.asarray(line_level, dtype=np.float64)
    if df.shape != image.shape or line_level.shape != image.shape:
        raise ValueError(
            f"场尺寸 {df.shape}/{line_level.shape} 与图像 {image.shape} 不一致"
        )
    # 距离越小越像边缘。5 - df 把“靠近直线”翻成 LSD 要的高幅值；远处截成 0。
    peak = max(float(np.percentile(df, 99)), 1e-6)
    x = 1.0 - df / peak
    modgrad_for_angle = line_neighborhood * np.clip(x, 0, 1)
    modgrad = line_neighborhood * np.clip(x ** 5, 0, 1)
    # modgrad = np.maximum(line_neighborhood - df, 0.0)
    # line_level 是直线方向。减 π/2 变成与之垂直的梯度方向，再由原图梯度
    # 在 θ 和 θ+π 里选更近的一侧，最后转回 level-line 角。mask 把首行首列标成无效。
    angles = preprocess_angle(line_level - M_PI / 2.0, image, mask=True)[0]
    angles = np.asarray(angles, dtype=np.float64).copy()
    # 伪梯度太弱（离预测直线太远）的像素不长线段，与 DeepLSD 的 grad_thresh 一致。
    angles[modgrad_for_angle < grad_thresh] = NOTDEF
    valid = angles != NOTDEF
    # 种子从最靠近直线的像素开始长，顺序约定与 ll_angle 的分桶一致。
    seeds = _seed_order(modgrad, valid, n_bins)
    return angles, modgrad, seeds


def region_grow(x, y, angles, used, prec):
    h, w = angles.shape
    reg = [(x, y)]
    reg_angle = angles[y, x]
    sumdx = math.cos(reg_angle)
    sumdy = math.sin(reg_angle)
    used[y, x] = USED
    i = 0
    while i < len(reg):
        cx, cy = reg[i]
        for xx in range(cx - 1, cx + 2):
            for yy in range(cy - 1, cy + 2):
                if 0 <= xx < w and 0 <= yy < h and used[yy, xx] != USED:
                    if isaligned(xx, yy, angles, reg_angle, prec):
                        used[yy, xx] = USED
                        reg.append((xx, yy))
                        sumdx += math.cos(angles[yy, xx])
                        sumdy += math.sin(angles[yy, xx])
                        reg_angle = math.atan2(sumdy, sumdx)
        i += 1
    return reg, reg_angle


def get_theta(reg, x, y, modgrad, reg_angle, prec):
    ixx = iyy = ixy = 0.0
    for px, py in reg:
        weight = modgrad[py, px]
        ixx += (py - y) * (py - y) * weight
        iyy += (px - x) * (px - x) * weight
        ixy -= (px - x) * (py - y) * weight
    if double_equal(ixx, 0.0) and double_equal(iyy, 0.0) and double_equal(ixy, 0.0):
        return reg_angle
    lam = 0.5 * (ixx + iyy - math.sqrt((ixx - iyy) ** 2 + 4.0 * ixy * ixy))
    theta = math.atan2(lam - ixx, ixy) if abs(ixx) > abs(iyy) else math.atan2(ixy, lam - iyy)
    temp1 = angle_diff(theta, reg_angle)
    if temp1 > prec:
        temp2 = angle_diff(theta + M_PI, reg_angle)
        if temp2 < prec:
            theta += M_PI
            if theta > M_PI:
                theta -= M_2_PI
        else:
            theta = (theta + M_PI) if temp2 <= temp1 else theta
            while theta <= -M_PI:
                theta += M_2_PI
            while theta > M_PI:
                theta -= M_2_PI
    return theta


def region2rect(reg, modgrad, reg_angle, prec, p, polarity=0):
    rec = Rect(prec=prec, p=p, polarity=polarity)
    weight = np.array([modgrad[py, px] for px, py in reg], dtype=np.float64)
    xs = np.array([px for px, _ in reg], dtype=np.float64)
    ys = np.array([py for _, py in reg], dtype=np.float64)
    wsum = float(weight.sum())
    if wsum <= 0.0:
        rec.x = float(xs.mean())
        rec.y = float(ys.mean())
    else:
        rec.x = float((xs * weight).sum() / wsum)
        rec.y = float((ys * weight).sum() / wsum)
    rec.theta = get_theta(reg, rec.x, rec.y, modgrad, reg_angle, prec)
    rec.dx = math.cos(rec.theta)
    rec.dy = math.sin(rec.theta)
    lproj = (xs - rec.x) * rec.dx + (ys - rec.y) * rec.dy
    wproj = -(xs - rec.x) * rec.dy + (ys - rec.y) * rec.dx
    l_min, l_max = float(lproj.min()), float(lproj.max())
    w_min, w_max = float(wproj.min()), float(wproj.max())
    rec.x1 = rec.x + l_min * rec.dx
    rec.y1 = rec.y + l_min * rec.dy
    rec.x2 = rec.x + l_max * rec.dx
    rec.y2 = rec.y + l_max * rec.dy
    rec.width = w_max - w_min
    if rec.width < 1.0:
        rec.width = 1.0
    return rec


def reduce_region_radius(reg, modgrad, reg_angle, prec, p, rec, used, density_th):
    density = len(reg) / (dist(rec.x1, rec.y1, rec.x2, rec.y2) * rec.width)
    if density >= density_th:
        return True, reg, rec
    xc, yc = float(reg[0][0]), float(reg[0][1])
    rad = max(dist(xc, yc, rec.x1, rec.y1), dist(xc, yc, rec.x2, rec.y2))
    while density < density_th:
        rad *= 0.75
        kept = []
        for px, py in reg:
            if dist(xc, yc, float(px), float(py)) > rad:
                used[py, px] = NOTUSED
            else:
                kept.append((px, py))
        reg = kept
        if len(reg) < 2:
            return False, reg, rec
        rec = region2rect(reg, modgrad, reg_angle, prec, p, polarity=rec.polarity)
        density = len(reg) / (dist(rec.x1, rec.y1, rec.x2, rec.y2) * rec.width)
    return True, reg, rec


def refine(reg, modgrad, reg_angle, prec, p, rec, used, angles, density_th):
    density = len(reg) / (dist(rec.x1, rec.y1, rec.x2, rec.y2) * rec.width)
    if density >= density_th:
        return True, reg, rec, reg_angle
    xc, yc = float(reg[0][0]), float(reg[0][1])
    ang_c = angles[reg[0][1], reg[0][0]]
    s_sum = 0.0
    s = 0.0
    n = 0
    for px, py in reg:
        used[py, px] = NOTUSED
        if dist(xc, yc, float(px), float(py)) < rec.width:
            ang_d = angle_diff_signed(angles[py, px], ang_c)
            s += ang_d
            s_sum += ang_d * ang_d
            n += 1
    if n == 0:
        return False, reg, rec, reg_angle
    mean_angle = s / n
    tau = 2.0 * math.sqrt((s_sum - 2.0 * mean_angle * s) / n + mean_angle * mean_angle)
    reg, reg_angle = region_grow(reg[0][0], reg[0][1], angles, used, tau)
    if len(reg) < 2:
        return False, reg, rec, reg_angle
    rec = region2rect(reg, modgrad, reg_angle, prec, p, polarity=rec.polarity)
    density = len(reg) / (dist(rec.x1, rec.y1, rec.x2, rec.y2) * rec.width)
    if density < density_th:
        ok, reg, rec = reduce_region_radius(reg, modgrad, reg_angle, prec, p, rec, used, density_th)
        return ok, reg, rec, reg_angle
    return True, reg, rec, reg_angle


def rect_improve(rec: Rect, angles, log_nt, log_eps):
    log_nfa = rect_nfa(rec, angles, log_nt)
    if log_nfa > log_eps:
        return log_nfa
    r = rec.copy()
    for _ in range(5):
        r.p /= 2.0
        r.prec = r.p * M_PI
        log_nfa_new = rect_nfa(r, angles, log_nt)
        if log_nfa_new > log_nfa:
            log_nfa = log_nfa_new
            rec.__dict__.update(r.__dict__)
    if log_nfa > log_eps:
        return log_nfa
    r = rec.copy()
    for _ in range(5):
        if r.width - 0.5 >= 0.5:
            r.width -= 0.5
            log_nfa_new = rect_nfa(r, angles, log_nt)
            if log_nfa_new > log_nfa:
                rec.__dict__.update(r.__dict__)
                log_nfa = log_nfa_new
    if log_nfa > log_eps:
        return log_nfa
    r = rec.copy()
    for _ in range(5):
        if r.width - 0.5 >= 0.5:
            r.x1 += -r.dy * 0.25
            r.y1 += r.dx * 0.25
            r.x2 += -r.dy * 0.25
            r.y2 += r.dx * 0.25
            r.width -= 0.5
            log_nfa_new = rect_nfa(r, angles, log_nt)
            if log_nfa_new > log_nfa:
                rec.__dict__.update(r.__dict__)
                log_nfa = log_nfa_new
    if log_nfa > log_eps:
        return log_nfa
    r = rec.copy()
    for _ in range(5):
        if r.width - 0.5 >= 0.5:
            r.x1 -= -r.dy * 0.25
            r.y1 -= r.dx * 0.25
            r.x2 -= -r.dy * 0.25
            r.y2 -= r.dx * 0.25
            r.width -= 0.5
            log_nfa_new = rect_nfa(r, angles, log_nt)
            if log_nfa_new > log_nfa:
                rec.__dict__.update(r.__dict__)
                log_nfa = log_nfa_new
    if log_nfa > log_eps:
        return log_nfa
    r = rec.copy()
    for _ in range(5):
        r.p /= 2.0
        r.prec = r.p * M_PI
        log_nfa_new = rect_nfa(r, angles, log_nt)
        if log_nfa_new > log_nfa:
            log_nfa = log_nfa_new
            rec.__dict__.update(r.__dict__)
    return log_nfa


def isArcSegment(reg, main_rect: Rect, ll_angles, pol):
    same_pol = opp_pol = 0
    reg_up = []
    reg_down = []
    for px, py in reg:
        pv = pol[py, px]
        if pv == SAME_POL:
            same_pol += 1
        elif pv == OPP_POL:
            opp_pol += 1
        if main_rect.dx * (px - main_rect.x) + main_rect.dy * (py - main_rect.y) >= 0:
            reg_up.append((px, py))
        else:
            reg_down.append((px, py))
    if (same_pol + opp_pol) > len(reg) / 2:
        main_rect.polarity = 1 if same_pol > opp_pol else -1
        return True
    if not reg_up or not reg_down:
        return False
    up_sin = sum(math.sin(ll_angles[py, px]) for px, py in reg_up)
    up_cos = sum(math.cos(ll_angles[py, px]) for px, py in reg_up)
    dn_sin = sum(math.sin(ll_angles[py, px]) for px, py in reg_down)
    dn_cos = sum(math.cos(ll_angles[py, px]) for px, py in reg_down)
    reg_up_theta = math.atan2(up_sin, up_cos)
    reg_down_theta = math.atan2(dn_sin, dn_cos)
    main_theta = math.atan2(up_sin + dn_sin, up_cos + dn_cos)
    temp1 = angle_diff_signed(reg_up_theta, main_theta)
    temp2 = angle_diff_signed(reg_down_theta, main_theta)
    thr = M_1_8_PI / 10.0
    if temp1 >= thr and temp2 <= -thr:
        main_rect.polarity = -1
        for px, py in reg:
            pol[py, px] = OPP_POL
        return True
    if temp1 <= -thr and temp2 >= thr:
        main_rect.polarity = 1
        for px, py in reg:
            pol[py, px] = SAME_POL
        return True
    return False


def LineSegmentDetection(
    image,
    scale=0.8,
    sigma_scale=0.6,
    quant=2.0,
    ang_th=22.5,
    log_eps=0.0,
    density_th=0.7,
    n_bins=1024,
    angles=None,
    modgrad=None,
    seeds=None,
    non_asl=None,
):
    """按原流程提取弧线，可选将通过密度和显著性检验的非弧区域写入列表。"""
    prec = M_PI * ang_th / 180.0
    p = ang_th / 180.0
    rho = quant / math.sin(prec)
    if angles is None:
        scaled = (
            gaussian_sampler(image, scale, sigma_scale)
            if scale != 1.0
            else image
        )
        angles, modgrad, seeds = ll_angle(scaled, rho, n_bins)
    ysize, xsize = angles.shape
    log_nt = 5.0 * (math.log10(xsize) + math.log10(ysize)) / 2.0 + math.log10(
        11.0
    )
    min_reg_size = int(-log_nt / math.log10(p))
    used = np.full((ysize, xsize), NOTUSED, dtype=np.uint8)
    pol = np.full((ysize, xsize), NOTDEF_POL, dtype=np.int8)
    region = np.zeros((ysize, xsize), dtype=np.int32)
    lines = []
    ls_count = 0
    # 普通线细化只允许重长当前被拒绝的区域，不能抢占后续 ASL 的像素。
    scratch = np.full_like(used, USED) if non_asl is not None else None
    for sx, sy in seeds:
        if used[sy, sx] != NOTUSED or angles[sy, sx] == NOTDEF:
            continue
        reg, reg_angle = region_grow(sx, sy, angles, used, prec)
        if len(reg) < min_reg_size:
            continue
        rec = region2rect(reg, modgrad, reg_angle, prec, p)
        is_arc = isArcSegment(reg, rec, angles, pol)
        if not is_arc and non_asl is None:
            continue
        original = reg
        ok, reg, rec, reg_angle = refine(
            reg,
            modgrad,
            reg_angle,
            prec,
            p,
            rec,
            used if is_arc else scratch,
            angles,
            density_th,
        )
        if not is_arc:
            # refine 会释放部分像素；下一个普通线候选必须从全封闭掩膜开始。
            for px, py in original:
                scratch[py, px] = USED
        if not ok:
            continue
        log_nfa = rect_improve(rec, angles, log_nt, log_eps)
        if log_nfa <= log_eps:
            continue
        rec.x1 += 0.5
        rec.y1 += 0.5
        rec.x2 += 0.5
        rec.y2 += 0.5
        if scale != 1.0:
            rec.x1 /= scale
            rec.y1 /= scale
            rec.x2 /= scale
            rec.y2 /= scale
        length = dist(rec.x1, rec.y1, rec.x2, rec.y2)
        if not is_arc:
            non_asl.append((rec, log_nfa, reg))
            continue
        ls_count += 1
        lines.append(
            (
                rec.x1,
                rec.y1,
                rec.x2,
                rec.y2,
                rec.dx,
                rec.dy,
                length,
                rec.polarity,
            )
        )
        for px, py in reg:
            region[py, px] = ls_count
    if lines:
        return np.asarray(lines, dtype=np.float64), region
    return np.zeros((0, 8), dtype=np.float64), region


def mylsd(image):
    return LineSegmentDetection(
        image, scale=0.8, sigma_scale=0.6, quant=2.0,
        ang_th=22.5, log_eps=0.0, density_th=0.7, n_bins=1024,
    )


def mylsd_from_fields(image, df, line_level, *, non_asl=None):
    """全分辨率 ASL：用 DeepLSD 场替换图像差分梯度。

    返回线段、region 和实际使用的场。可选列表 non_asl 接收非弧线段。
    """
    angles, modgrad, seeds = ll_angle_from_fields(image, df, line_level)
    lines, region = LineSegmentDetection(
        image,
        scale=1.0,
        sigma_scale=0.6,
        quant=2.0,
        ang_th=22.5,
        log_eps=0.0,
        density_th=0.7,
        n_bins=1024,
        angles=angles,
        modgrad=modgrad,
        seeds=seeds,
        non_asl=non_asl,
    )
    return lines, region, angles, modgrad


# ---------------------------------------------------------------------------
# clustering (meanShift / cluster2DPoints / cluster1DDatas)
# ---------------------------------------------------------------------------
def meanShift(points, init_points, sigma=1.0, window_size=2.0,
              accuracy_tolerance=1e-6, iter_times=50):
    points = np.asarray(points, dtype=np.float64)
    inits = np.asarray(init_points, dtype=np.float64).copy()
    finals = inits.copy()
    if points.size == 0 or inits.size == 0:
        return finals
    sigma2 = sigma * sigma
    radius2 = window_size * window_size
    for loop in range(inits.shape[0]):
        current = inits[loop].copy()
        for _ in range(iter_times):
            diff = points - current
            dist2 = np.sum(diff * diff, axis=1)
            mask = dist2 <= radius2
            if not np.any(mask):
                break
            w = np.exp(-dist2[mask] / sigma2)
            denom = float(np.sum(w))
            if denom == 0.0:
                break
            new_pos = (w[:, None] * points[mask]).sum(axis=0) / denom
            if np.sqrt(np.sum((new_pos - current) ** 2)) < accuracy_tolerance:
                current = new_pos
                break
            current = new_pos
        finals[loop] = current
    return finals


def clusterByDistance(points, distance_threshold, number_control=40):
    points = np.asarray(points, dtype=np.float64)
    n_points, n_dims = points.shape
    threshold2 = distance_threshold * distance_threshold
    if n_points == 1:
        return points.copy()
    labeled = np.zeros(n_points, dtype=np.uint8)
    centers = []
    for i in range(n_points):
        if labeled[i]:
            continue
        labeled[i] = 1
        acc = points[i].copy()
        count = 1
        for j in range(i + 1, n_points):
            if labeled[j]:
                continue
            d = float(np.sum((acc / count - points[j]) ** 2))
            if d <= threshold2:
                count += 1
                acc += points[j]
                labeled[j] = 1
                if count >= number_control:
                    break
        centers.append(acc / count)
    if not centers:
        return np.zeros((0, n_dims), dtype=np.float64)
    return np.vstack(centers)


def cluster2DPoints(points, distance_tolerance):
    points = np.asarray(points, dtype=np.float64)
    if points.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    xmax = float(points[:, 0].max())
    xmin = float(points[:, 0].min())
    ymax = float(points[:, 1].max())
    ymin = float(points[:, 1].min())
    xmax += xmax * 0.02
    xmin -= xmin * 0.02
    ymax += ymax * 0.02
    ymin -= ymin * 0.02
    xdelta = xmax - xmin
    ydelta = ymax - ymin
    nbins_x = max(1, int(np.ceil(xdelta / distance_tolerance))) if xdelta != 0 else 1
    nbins_y = max(1, int(np.ceil(ydelta / distance_tolerance))) if ydelta != 0 else 1
    bins = np.zeros((nbins_y, nbins_x, 3), dtype=np.float64)
    for px, py in points:
        x = int((px - xmin) / xdelta * nbins_x + 0.5) if xdelta != 0 else 0
        y = int((py - ymin) / ydelta * nbins_y + 0.5) if ydelta != 0 else 0
        x = min(max(x, 0), nbins_x - 1)
        y = min(max(y, 0), nbins_y - 1)
        bins[y, x, 0] += px
        bins[y, x, 1] += py
        bins[y, x, 2] += 1
    occupied = bins[:, :, 2] > 0
    if not np.any(occupied):
        return np.zeros((0, 2), dtype=np.float64)
    init = np.column_stack((
        bins[:, :, 0][occupied] / bins[:, :, 2][occupied],
        bins[:, :, 1][occupied] / bins[:, :, 2][occupied],
    ))
    drifted = meanShift(points, init, sigma=1.0, window_size=distance_tolerance,
                        accuracy_tolerance=1e-6, iter_times=50)
    return clusterByDistance(drifted, distance_tolerance / 2.0, number_control=40)


def cluster1DDatas(datas, distance_tolerance):
    datas = np.asarray(datas, dtype=np.float64).ravel()
    if datas.size == 0:
        return np.zeros(0, dtype=np.float64)
    rmin = float(datas.min())
    rmax = float(datas.max())
    rmax += rmin * 0.02
    rmin -= rmin * 0.02
    rdelta = rmax - rmin
    nbins_r = max(1, int(np.ceil(rdelta / distance_tolerance))) if rdelta != 0 else 1
    acc = np.zeros(nbins_r, dtype=np.float64)
    cnt = np.zeros(nbins_r, dtype=np.int32)
    for v in datas:
        r = int((v - rmin) / rdelta * nbins_r + 0.5) if rdelta != 0 else 0
        r = min(max(r, 0), nbins_r - 1)
        acc[r] += v
        cnt[r] += 1
    mask = cnt > 0
    if not np.any(mask):
        return np.zeros(0, dtype=np.float64)
    init = (acc[mask] / cnt[mask]).reshape(-1, 1)
    drifted = meanShift(datas.reshape(-1, 1), init, sigma=1.0,
                        window_size=distance_tolerance, accuracy_tolerance=1e-6,
                        iter_times=20)
    return clusterByDistance(drifted, distance_tolerance / 2.0, number_control=40).ravel()


# ---------------------------------------------------------------------------
# ellipse fitting (fitEllipse / fitEllipse2 / ellipse2Param)
# ---------------------------------------------------------------------------
def _constraint_matrix():
    c = np.zeros((6, 6), dtype=np.float64)
    c[0, 2] = 2.0
    c[1, 1] = -1.0
    c[2, 0] = 2.0
    return c


def scatter_matrix(xy):
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[0] == 0:
        return np.zeros((6, 6), dtype=np.float64)
    x, y = xy[:, 0], xy[:, 1]
    d = np.column_stack((x * x, x * y, y * y, x, y, np.ones_like(x)))
    return d.T @ d


def ellipse2Param(coeff):
    a, b, c, d, e, f = [float(v) for v in coeff]
    thetarad = 0.5 * np.arctan2(b, a - c)
    cost, sint = np.cos(thetarad), np.sin(thetarad)
    ao = f
    au = d * cost + e * sint
    av = -d * sint + e * cost
    auu = a * cost * cost + c * sint * sint + b * sint * cost
    avv = a * sint * sint + c * cost * cost - b * sint * cost
    if auu == 0.0 or avv == 0.0:
        return None
    tu, tv = -au / (2.0 * auu), -av / (2.0 * avv)
    w = ao - auu * tu * tu - avv * tv * tv
    u = tu * cost - tv * sint
    v = tu * sint + tv * cost
    ru, rv = -w / auu, -w / avv
    if ru <= 0.0 or rv <= 0.0:
        return None
    ru, rv = np.sqrt(ru), np.sqrt(rv)
    param = np.array([u, v, ru, rv, thetarad], dtype=np.float64)
    if ru < rv:
        param[2], param[3] = rv, ru
        param[4] += M_1_2_PI if thetarad < 0 else -M_1_2_PI
        if thetarad < -M_1_2_PI:
            param[4] += np.pi
        if thetarad > M_1_2_PI:
            param[4] -= np.pi
    return param


def fitEllipse2(s, force_a_positive=True):
    s = np.asarray(s, dtype=np.float64)
    try:
        evals, evecs = eig(s, _constraint_matrix(), overwrite_a=False,
                           overwrite_b=False, check_finite=False)
    except Exception:
        return None
    best = None
    best_val = -0.005
    for i in range(evals.shape[0]):
        re = float(np.real(evals[i]))
        im = float(np.imag(evals[i]))
        if (not np.isfinite(re)) or abs(im) > 1e-12:
            continue
        if re > -EPS_FIT:
            best = i
        elif re >= best_val:
            best_val = re
            best = i
    if best is None:
        return None
    vec = np.real(evecs[:, best])
    if force_a_positive and vec[0] < 0:
        vec = -vec
    return vec


def fitEllipsePoints(xy):
    xy = np.asarray(xy, dtype=np.float64)
    if xy.shape[0] < 6:
        return None
    coeff = fitEllipse2(scatter_matrix(xy), force_a_positive=False)
    if coeff is None:
        return None
    return ellipse2Param(coeff)


# ---------------------------------------------------------------------------
# grouping / pairing
# ---------------------------------------------------------------------------
def rotate_angle(start_angle, end_angle, polarity):
    if start_angle < 0:
        start_angle += M_2_PI
    if end_angle < 0:
        end_angle += M_2_PI
    coverage = start_angle - end_angle if polarity == 1 else end_angle - start_angle
    if coverage < 0:
        coverage += M_2_PI
    return coverage


def groupLSs(lines, region, scale=0.8):
    line_num = int(lines.shape[0])
    if line_num == 0:
        return []
    imgy, imgx = region.shape
    region = region.copy()
    label = np.zeros(line_num, dtype=np.uint8)
    groups = []
    for i in range(line_num):
        if label[i] != 0:
            continue
        group_up = [i]
        is_end = 0
        current = i
        while is_end == 0:
            label[current] = 1
            dir1x, dir1y = lines[current, 4], lines[current, 5]
            if lines[current, 7] == 1:
                dir2x = (dir1x + dir1y) * SQRT2_2
                dir2y = (-dir1x + dir1y) * SQRT2_2
            else:
                dir2x = (dir1x - dir1y) * SQRT2_2
                dir2y = (dir1x + dir1y) * SQRT2_2
            votes = {}
            for j in range(1, 5):
                for k in range(1, 5):
                    xx = int(lines[current, 2] * scale + j * dir1x + k * dir2x)
                    yy = int(lines[current, 3] * scale + j * dir1y + k * dir2y)
                    if xx < 0 or xx >= imgx or yy < 0 or yy >= imgy:
                        continue
                    temp = int(region[yy, xx])
                    if temp > 0:
                        region[yy, xx] = -temp
                        votes[temp - 1] = votes.get(temp - 1, 0) + 1
            xx, temp = -1, 0
            for idx, cnt in votes.items():
                if cnt > temp:
                    temp, xx = cnt, idx
            if temp >= 5 and xx >= 0 and label[xx] == 0 and lines[xx, 7] == lines[i, 7]:
                prev = group_up[-1]
                start_angle = math.atan2(lines[prev, 5], lines[prev, 4])
                end_angle = math.atan2(lines[xx, 5], lines[xx, 4])
                if rotate_angle(start_angle, end_angle, int(lines[i, 7])) <= M_3_8_PI:
                    group_up.append(xx)
                    current = xx
                else:
                    is_end = 1
            else:
                is_end = 1

        group_down = [i]
        is_end = 0
        current = i
        while is_end == 0:
            label[current] = 1
            dir1x, dir1y = -lines[current, 4], -lines[current, 5]
            if lines[current, 7] == 1:
                dir2x = (dir1x - dir1y) * SQRT2_2
                dir2y = (dir1x + dir1y) * SQRT2_2
            else:
                dir2x = (dir1x + dir1y) * SQRT2_2
                dir2y = (-dir1x + dir1y) * SQRT2_2
            votes = {}
            for j in range(1, 5):
                for k in range(1, 5):
                    xx = int(lines[current, 0] * scale + j * dir1x + k * dir2x)
                    yy = int(lines[current, 1] * scale + j * dir1y + k * dir2y)
                    if xx < 0 or xx >= imgx or yy < 0 or yy >= imgy:
                        continue
                    temp = int(region[yy, xx])
                    if temp > 0:
                        region[yy, xx] = -temp
                        votes[temp - 1] = votes.get(temp - 1, 0) + 1
            xx, temp = -1, 0
            for idx, cnt in votes.items():
                if cnt > temp:
                    temp, xx = cnt, idx
            if temp >= 5 and xx >= 0 and label[xx] == 0 and lines[xx, 7] == lines[i, 7]:
                prev = group_down[-1]
                start_angle = math.atan2(lines[prev, 5], lines[prev, 4])
                end_angle = math.atan2(lines[xx, 5], lines[xx, 4])
                if rotate_angle(end_angle, start_angle, int(lines[i, 7])) < M_3_8_PI:
                    group_down.append(xx)
                    current = xx
                else:
                    is_end = 1
            else:
                is_end = 1
        groups.append(list(reversed(group_down)) + group_up[1:])
    return groups


def calcuGroupCoverage(lines, groups):
    coverages = np.zeros(len(groups), dtype=np.float64)
    for i, g in enumerate(groups):
        if g:
            start_angle = math.atan2(lines[g[0], 5], lines[g[0], 4])
            end_angle = math.atan2(lines[g[-1], 5], lines[g[-1], 4])
            coverages[i] = rotate_angle(start_angle, end_angle, int(lines[g[0], 7]))
    return coverages


def isEllipseEqual(e1, e2, centers_distance_threshold, semimajor_errorratio,
                   semiminor_errorratio, angle_errorratio, iscircle_ratio):
    con1 = (abs(e1[0] - e2[0]) < centers_distance_threshold and
            abs(e1[1] - e2[1]) < centers_distance_threshold and
            abs(e1[2] - e2[2]) / max(e1[2], e2[2]) < semimajor_errorratio and
            abs(e1[3] - e2[3]) / min(e1[3], e2[3]) < semiminor_errorratio)
    con2 = e1[3] / e1[2] >= iscircle_ratio
    con3 = e2[3] / e2[2] >= iscircle_ratio
    con4 = ((con2 and con3) or
            ((not con2) and (not con3) and abs(e1[4] - e2[4]) <= angle_errorratio * math.pi))
    return con1 and con4


def regionLimitation(p_g1s, g1s_dir, p_g1e, g1e_dir, p_g2s, g2s_dir,
                     p_g2e, g2e_dir, polarity, region_limitation_dis_tolerance):
    theta = math.atan2(p_g1e[1] - p_g1s[1], p_g1e[0] - p_g1s[0])
    g1m = (math.cos(theta), math.sin(theta))
    theta = math.atan2(p_g2e[1] - p_g2s[1], p_g2e[0] - p_g2s[0])
    g2m = (math.cos(theta), math.sin(theta))

    def arc_dir(ls, pol):
        return (ls[1], -ls[0]) if pol == 1 else (-ls[1], ls[0])

    g1s_a, g1e_a, g1m_a = arc_dir(g1s_dir, polarity), arc_dir(g1e_dir, polarity), arc_dir(g1m, polarity)
    g2s_a, g2e_a, g2m_a = arc_dir(g2s_dir, polarity), arc_dir(g2e_dir, polarity), arc_dir(g2m, polarity)
    t1 = (p_g2e[0] - p_g1s[0], p_g2e[1] - p_g1s[1])
    t2 = (p_g2s[0] - p_g1e[0], p_g2s[1] - p_g1e[1])
    t3 = ((t1[0] + t2[0]) / 2.0, (t1[1] + t2[1]) / 2.0)
    tol = region_limitation_dis_tolerance

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1]

    return (dot(g1s_a, t1) >= tol and dot(g1e_a, t2) >= tol and
            dot(g1m_a, t3) >= tol and -dot(g2e_a, t1) >= tol and
            -dot(g2s_a, t2) >= tol and -dot(g2m_a, t3) >= tol)


def _validate_group_inliers(lines, group, coefficients, angles, distance_tolerance):
    first_inliers = []
    h, w = angles.shape
    for li in group:
        rec = Rect()
        rec.x1, rec.y1, rec.x2, rec.y2 = lines[li, 0:4]
        rec.x = (rec.x1 + rec.x2) / 2.0
        rec.y = (rec.y1 + rec.y2) / 2.0
        rec.dx, rec.dy = lines[li, 4], lines[li, 5]
        rec.width = 3 * distance_tolerance
        rec_support = rec_inliers = 0
        polarity = lines[li, 7]
        for x, y in iter_rect_pixels(rec):
            if 0 <= x < w and 0 <= y < h:
                temp = angles[y, x]
                if temp != NOTDEF:
                    nx = coefficients[0] * x + (coefficients[1] * y + coefficients[3]) / 2.0
                    ny = coefficients[2] * y + (coefficients[1] * x + coefficients[4]) / 2.0
                    point_normal = math.atan2(-ny, -nx) if polarity == 1 else math.atan2(ny, nx)
                    rec_inliers += 1
                    if angle_diff(point_normal, temp) <= M_1_8_PI:
                        rec_support += 1
                        first_inliers.append((x, y))
        if not (rec_support > 0 and (rec_support >= 0.8 * lines[li, 6] or
                                     rec_support / max(rec_inliers, 1) >= 0.6)):
            return False, first_inliers
    return True, first_inliers


def calcEllipseParametersAndValidate(lines, groups, first_ind, second_ind,
                                     fit_s1, fit_s2, angles, distance_tolerance,
                                     group_inliers_num):
    s = fit_s1.copy() if fit_s2 is None or second_ind < 0 else fit_s1 + fit_s2
    coeff = fitEllipse2(s, force_a_positive=True)
    if coeff is None:
        return None
    param = ellipse2Param(coeff)
    if param is None:
        return None
    h, w = angles.shape
    if (min(param[2], param[3]) < 3 * distance_tolerance or
            max(param[2], param[3]) > min(w, h) or
            param[0] < 0 or param[0] > w or param[1] < 0 or param[1] > h):
        return None

    flag1, g1_inliers = _validate_group_inliers(
        lines, groups[first_ind], coeff, angles, distance_tolerance)
    if flag1 and len(g1_inliers) >= 0.8 * group_inliers_num[first_ind]:
        if len(g1_inliers) >= group_inliers_num[first_ind]:
            group_inliers_num[first_ind] = len(g1_inliers)
    else:
        flag1 = False

    if second_ind < 0 or fit_s2 is None:
        ell = param.copy()
        if flag1 and g1_inliers:
            param2 = fitEllipsePoints(np.asarray(g1_inliers, dtype=np.float64))
            if param2 is not None and isEllipseEqual(
                    param2, param, 3 * distance_tolerance, 0.1, 0.1, 0.1, 0.9):
                ell = param2
        return ell

    if not flag1:
        return None
    flag2, g2_inliers = _validate_group_inliers(
        lines, groups[second_ind], coeff, angles, distance_tolerance)
    if flag2 and len(g2_inliers) >= 0.8 * group_inliers_num[second_ind]:
        if len(g2_inliers) >= group_inliers_num[second_ind]:
            group_inliers_num[second_ind] = len(g2_inliers)
    else:
        flag2 = False
    if not (flag1 and flag2):
        return None
    pts = np.asarray(g1_inliers + g2_inliers, dtype=np.float64)
    param2 = fitEllipsePoints(pts)
    sma = 0.25 if param[2] <= 50 else (0.15 if param[2] <= 100 else 0.1)
    smi = 0.25 if param[3] <= 50 else (0.15 if param[3] <= 100 else 0.1)
    if param[2] <= 50 and param[3] <= 50:
        circ = 0.75
    elif 50 <= param[2] <= 100 and 50 <= param[3] <= 100:
        circ = 0.85
    else:
        circ = 0.9
    if param2 is not None and isEllipseEqual(
            param2, param, 3 * distance_tolerance, sma, smi, 0.1, circ):
        return param2
    return None


def getValidInitialEllipseSet(lines, groups, coverages, angles,
                              distance_tolerance, specified_polarity):
    groups_num = len(groups)
    if groups_num == 0:
        return []
    fit_mats = []
    for g in groups:
        pts = []
        for li in g:
            pts.append((lines[li, 0], lines[li, 1]))
            pts.append((lines[li, 2], lines[li, 3]))
        fit_mats.append(scatter_matrix(np.asarray(pts, dtype=np.float64)))
    support_num = [0] * groups_num
    initials = []
    for i in range(groups_num):
        if coverages[i] < M_4_9_PI:
            continue
        if specified_polarity != 0 and lines[groups[i][0], 7] != specified_polarity:
            continue
        ell = calcEllipseParametersAndValidate(
            lines, groups, i, -1, fit_mats[i], None, angles,
            distance_tolerance, support_num)
        if ell is not None:
            initials.append(ell)
    for i in range(groups_num - 1):
        for j in range(i + 1, groups_num):
            if specified_polarity != 0 and lines[groups[i][0], 7] != specified_polarity:
                continue
            if lines[groups[i][0], 7] != lines[groups[j][0], 7]:
                continue
            if len(groups[i]) + len(groups[j]) < 3:
                continue
            i0, i1 = groups[i][0], groups[i][-1]
            j0, j1 = groups[j][0], groups[j][-1]
            p_g1s = (lines[i0, 0], lines[i0, 1])
            g1s = (lines[i0, 4], lines[i0, 5])
            p_g1e = (lines[i1, 2], lines[i1, 3])
            g1e = (lines[i1, 4], lines[i1, 5])
            p_g2s = (lines[j0, 0], lines[j0, 1])
            g2s = (lines[j0, 4], lines[j0, 5])
            p_g2e = (lines[j1, 2], lines[j1, 3])
            g2e = (lines[j1, 4], lines[j1, 5])
            polarity = lines[j0, 7]
            if not regionLimitation(p_g1s, g1s, p_g1e, g1e, p_g2s, g2s, p_g2e, g2e,
                                    polarity, -3 * distance_tolerance):
                continue
            ell = calcEllipseParametersAndValidate(
                lines, groups, i, j, fit_mats[i], fit_mats[j], angles,
                distance_tolerance, support_num)
            if ell is not None:
                initials.append(ell)
    return initials


def generateEllipseCandidatesFromPairs(initials, distance_tolerance):
    if not initials:
        return np.zeros((0, 5), dtype=np.float64)
    arr = np.asarray(initials, dtype=np.float64)
    n = arr.shape[0]
    centers = cluster2DPoints(arr[:, 0:2], distance_tolerance)
    if centers.shape[0] == 0:
        return np.zeros((0, 5), dtype=np.float64)
    assign_c = np.array([int(np.argmin(np.sum((centers - arr[i, 0:2]) ** 2, axis=1)))
                         for i in range(n)], dtype=np.int32)
    candidates = []
    for ci in range(centers.shape[0]):
        idx = np.flatnonzero(assign_c == ci)
        if idx.size == 0:
            continue
        phis_pts = arr[idx, 4]
        phis = cluster1DDatas(phis_pts, 0.0873)
        if phis.size == 0:
            continue
        assign_p = np.array([int(np.argmin((phis - phi) ** 2)) for phi in phis_pts], dtype=np.int32)
        for pj in range(phis.size):
            sub = idx[assign_p == pj]
            if sub.size == 0:
                continue
            axes = cluster2DPoints(arr[sub][:, 2:4], distance_tolerance)
            for ax in axes:
                candidates.append((centers[ci, 0], centers[ci, 1], ax[0], ax[1], phis[pj]))
    if not candidates:
        return np.zeros((0, 5), dtype=np.float64)
    return np.asarray(candidates, dtype=np.float64)


# ---------------------------------------------------------------------------
# gradients (calculateGradient2 / calculateGradient3)
# ---------------------------------------------------------------------------
def _nonmax_suppress(angles, mod, threshold):
    imgy, imgx = angles.shape
    for y in range(1, imgy - 1):
        for x in range(1, imgx - 1):
            value = angles[y, x]
            m = mod[y, x]
            if m < threshold:
                angles[y, x] = NOTDEF
                continue
            if ((-M_1_8_PI < value <= M_1_8_PI) or value <= -M_7_8_PI or value > M_7_8_PI):
                if m <= mod[y, x + 1] or m <= mod[y, x - 1]:
                    angles[y, x] = NOTDEF
            elif ((M_1_8_PI < value <= M_3_8_PI) or (-M_7_8_PI < value <= -M_5_8_PI)):
                if m <= mod[y - 1, x - 1] or m <= mod[y + 1, x + 1]:
                    angles[y, x] = NOTDEF
            elif ((M_3_8_PI < value <= M_5_8_PI) or (-M_5_8_PI < value <= -M_3_8_PI)):
                if m <= mod[y - 1, x] or m <= mod[y + 1, x]:
                    angles[y, x] = NOTDEF
            else:
                if m <= mod[y - 1, x + 1] or m <= mod[y + 1, x - 1]:
                    angles[y, x] = NOTDEF


def calculateGradient2(gray):
    imgy, imgx = gray.shape
    angles = np.full((imgy, imgx), NOTDEF, dtype=np.float64)
    mod = np.full((imgy, imgx), NOTDEF, dtype=np.float64)
    if imgx < 3 or imgy < 3:
        return angles
    interior = (slice(1, imgy - 1), slice(1, imgx - 1))
    com1 = gray[:-2, 2:] - gray[2:, :-2]
    com2 = gray[2:, 2:] - gray[:-2, :-2]
    gx = (com1 + com2 + 2.0 * (gray[1:-1, 2:] - gray[1:-1, :-2])) / (8.0 * 255.0)
    gy = (-com1 + com2 + 2.0 * (gray[2:, 1:-1] - gray[:-2, 1:-1])) / (8.0 * 255.0)
    norm = np.sqrt(gx * gx + gy * gy)
    mod[interior] = norm
    angles[interior] = np.arctan2(gy, gx)
    threshold = 2.0 * np.sqrt(float(np.sum(norm * norm)) / (imgx * imgy))
    _nonmax_suppress(angles, mod, threshold)
    return angles


def calculateGradient3(gray_u8):
    imgy, imgx = gray_u8.shape
    dx = cv2.Sobel(gray_u8, cv2.CV_16S, 1, 0, ksize=3)
    dy = cv2.Sobel(gray_u8, cv2.CV_16S, 0, 1, ksize=3)
    mag = np.abs(dx).astype(np.float32) + np.abs(dy).astype(np.float32)
    max_grad = float(mag.max()) if mag.size else 0.0
    num_bins = 64
    bin_size = int(np.floor(max_grad / num_bins + 0.5)) + 1
    if bin_size < 1:
        bin_size = 1
    bins = np.bincount((mag.astype(np.int32) // bin_size).ravel(), minlength=num_bins)[:num_bins]
    target = float(imgy * imgx * 0.9)
    total = 0.0
    high_thresh = 0
    while total < target and high_thresh < num_bins:
        total += float(bins[high_thresh])
        high_thresh += 1
    high_thresh *= bin_size
    low_thresh = int(np.floor(0.3 * high_thresh))
    edge = cv2.Canny(gray_u8, low_thresh, high_thresh, apertureSize=3, L2gradient=False)
    angles = np.full((imgy, imgx), NOTDEF, dtype=np.float64)
    mask = edge > 0
    angles[mask] = np.arctan2(dy[mask].astype(np.float64), dx[mask].astype(np.float64))
    return angles


def _edge_points_and_normals(angles):
    h, w = angles.shape
    xs, ys, nxs, nys = [], [], [], []
    for c in range(w):
        for r in range(h):
            a = angles[r, c]
            if a != NOTDEF:
                xs.append(c)
                ys.append(r)
                nxs.append(float(np.cos(a)))
                nys.append(float(np.sin(a)))
    edge = np.zeros((h, w), dtype=np.uint8)
    edge[angles != NOTDEF] = 255
    if not xs:
        return (np.zeros((0, 2), dtype=np.float64),
                np.zeros((0, 2), dtype=np.float64), edge)
    points = np.column_stack((np.asarray(xs, dtype=np.float64),
                              np.asarray(ys, dtype=np.float64)))
    normals = np.column_stack((np.asarray(nxs, dtype=np.float64),
                               np.asarray(nys, dtype=np.float64)))
    return points, normals, edge


def generateEllipseCandidates(I, edge_process_select=2, specified_polarity=0, verbose=True):
    """Port of mexFunction.

    Parameters
    ----------
    I : ndarray, gray or BGR
    edge_process_select : int
        C++ control flow (comments in MATLAB are swapped):
        1 -> Sobel (calculateGradient2), otherwise Canny (calculateGradient3).
        Official demo uses 2 (Canny).
    specified_polarity : int
        1 positive, -1 negative, 0 both.

    Returns
    -------
    candidates : (K, 5)  x, y, a, b, phi
    edge : uint8
    normals : (N, 2)
    lsimg : unused placeholder (None) unless needed
    points : (N, 2)
    """
    if I.ndim == 3:
        gray_u8 = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY)
    else:
        gray_u8 = I
    if gray_u8.dtype != np.uint8:
        gray_u8 = gray_u8.astype(np.uint8)
    gray = gray_u8.astype(np.float64)
    lines, region = mylsd(gray)
    if verbose:
        print("The number of output arc-support line segments: %i" % lines.shape[0])
    groups = groupLSs(lines, region)
    coverages = calcuGroupCoverage(lines, groups)
    if verbose:
        print("The number of arc-support groups:%i" % len(groups))
    if edge_process_select == 1:
        angles = calculateGradient2(gray)
    else:
        angles = calculateGradient3(gray_u8)
    distance_tolerance = 2.0
    initials = getValidInitialEllipseSet(
        lines, groups, coverages, angles, distance_tolerance, specified_polarity)
    if verbose:
        print("The number of initial ellipses：%i " % len(initials))
    candidates = generateEllipseCandidatesFromPairs(initials, distance_tolerance)
    if verbose:
        print("The number of ellipse candidates: %i " % candidates.shape[0])
    points, normals, edge = _edge_points_and_normals(angles)
    if verbose:
        print("edge pixel number: %i" % points.shape[0])
    return candidates, edge, normals, points
