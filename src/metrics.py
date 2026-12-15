"""
Bộ chỉ số đánh giá mở rộng: 16 chỉ số, 4 nhóm (trước đây chỉ có 3).
Phần ở file này là numpy thuần (kiểm thử được không cần torch). 5 chỉ số cần torch/VGG
(sharp, art, style, content_dist, gram) được tính trong suite.py nhưng khai báo metadata ở đây.

Mọi mảng ảnh: float32 HxWx3 trong [0,1].
"""
import numpy as np
from imgops import luma, sobel

# ---------------------------------------------------------------- registry
# dir: "up" (cao hơn tốt hơn) | "down" (thấp hơn tốt hơn) | "near" (càng gần target càng tốt)
REGISTRY = [
    # key, tên đầy đủ, tên ngắn (biểu đồ), nhóm, dir, target, định dạng, nguồn
    dict(key="sharp", name="Độ nét (Sobel TB)", short="Độ nét", group="Chi tiết & độ nét", dir="up", fmt=".4f", src="torch"),
    dict(key="lap_detail", name="Chi tiết mịn (Laplacian đa tỉ lệ)", short="Chi tiết mịn", group="Chi tiết & độ nét", dir="up", fmt=".4f", src="np"),
    dict(key="hf_ret", name="Năng lượng tần số cao (so với ảnh nội dung)", short="Năng lượng HF", group="Chi tiết & độ nét", dir="up", fmt=".3f", src="np"),
    dict(key="local_contrast", name="Tương phản cục bộ (cửa sổ 15×15)", short="Tương phản cục bộ", group="Chi tiết & độ nét", dir="up", fmt=".4f", src="np"),
    dict(key="art", name="Đỉnh phổ tần số cao (log) — lưới/răng cưa", short="Đỉnh phổ HF", group="Artifact kiểu AI", dir="down", fmt=".3f", src="torch"),
    dict(key="grid", name="Lưới 4/8px (tỉ lệ biên khối, lý tưởng 1.0)", short="Lưới 4/8px", group="Artifact kiểu AI", dir="near", target=1.0, fmt=".3f", src="np"),
    dict(key="flat_noise", name="Nhiễu ở vùng phẳng (bầu trời, tường…)", short="Nhiễu vùng phẳng", group="Artifact kiểu AI", dir="down", fmt=".4f", src="np"),
    dict(key="overshoot", name="% điểm ảnh vượt [0,1] (viền sáng/tối quá tay)", short="Vượt dải màu %", group="Artifact kiểu AI", dir="down", fmt=".3f", src="np"),
    dict(key="edge_corr", name="Tương quan biên với ảnh nội dung", short="Tương quan biên", group="Giữ nội dung", dir="up", fmt=".3f", src="np"),
    dict(key="ssim_cs", name="Cấu trúc SSIM (contrast-structure, luma)", short="SSIM cấu trúc", group="Giữ nội dung", dir="up", fmt=".3f", src="np"),
    dict(key="content_dist", name="Khoảng cách nội dung (VGG relu4_1)", short="Nội dung VGG", group="Giữ nội dung", dir="down", fmt=".4f", src="torch"),
    dict(key="style", name="Khoảng cách style (VGG mean/std)", short="Style VGG", group="Khớp style", dir="down", fmt=".4f", src="torch"),
    dict(key="gram", name="Khoảng cách texture (Gram relu2/relu3)", short="Texture Gram", group="Khớp style", dir="down", fmt=".5f", src="torch"),
    dict(key="color_wass", name="Phân bố màu so với style (Wasserstein)", short="Phân bố màu", group="Khớp style", dir="down", fmt=".4f", src="np"),
    dict(key="colorfulness", name="Lệch độ rực màu so với style", short="Độ rực màu", group="Khớp style", dir="down", fmt=".4f", src="np"),
    dict(key="range_diff", name="Lệch dải tương phản (p99−p1) so với style", short="Dải tương phản", group="Khớp style", dir="down", fmt=".4f", src="np"),
]
BY_KEY = {m["key"]: m for m in REGISTRY}
GROUPS = []
for _m in REGISTRY:
    if _m["group"] not in GROUPS:
        GROUPS.append(_m["group"])


def score(m, v):
    """Điểm quy đổi: càng cao càng tốt."""
    if m["dir"] == "up":
        return v
    if m["dir"] == "down":
        return -v
    return -abs(v - m.get("target", 0.0))


def compare(m, vo, vn, tol=0.005):
    """+1 nếu Plus (mới) tốt hơn, -1 nếu kém hơn, 0 nếu ngang (sai khác < tol tương đối)."""
    so, sn = score(m, vo), score(m, vn)
    ref = max(abs(so), abs(sn), 1e-9)
    if abs(sn - so) <= tol * ref:
        return 0
    return 1 if sn > so else -1


# ---------------------------------------------------------------- filters
def _box(g, r):
    k = 2 * r + 1
    p = np.pad(g.astype(np.float64), r, mode="reflect")
    c = np.cumsum(p, axis=0)
    c = np.concatenate([np.zeros((1, c.shape[1])), c], 0)
    p = c[k:] - c[:-k]
    c = np.cumsum(p, axis=1)
    c = np.concatenate([np.zeros((c.shape[0], 1)), c], 1)
    return ((c[:, k:] - c[:, :-k]) / (k * k)).astype(np.float32)


def _sep(g, k):
    k = np.asarray(k, np.float32)
    r = len(k) // 2
    p = np.pad(g, r, mode="reflect")
    H, W = g.shape
    t = sum(k[i] * p[i:i + H, :] for i in range(len(k)))
    return sum(k[j] * t[:, j:j + W] for j in range(len(k)))


def _gauss(sigma=1.5, r=5):
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def _lap(g):
    p = np.pad(g, 1, mode="reflect")
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * g


def _avg2(g):
    h, w = g.shape
    g = g[: h // 2 * 2, : w // 2 * 2]
    return (g[0::2, 0::2] + g[1::2, 0::2] + g[0::2, 1::2] + g[1::2, 1::2]) / 4


def _sub(a, n=1_500_000):
    """Lấy mẫu thưa để percentile/quantile nhanh trên ảnh lớn."""
    a = np.asarray(a).ravel()
    return a if a.size <= n else a[:: int(np.ceil(a.size / n))]


# ---------------------------------------------------------------- tham chiếu (nội dung + style)
class Ref:
    """Giữ các đại lượng suy ra từ ảnh nội dung/style, dùng chung cho nhiều model."""

    def __init__(self, content, style):
        self.content, self.style = content, style
        self.g_c = luma(content).astype(np.float32)
        self.g_s = luma(style).astype(np.float32)
        s = _box(sobel(self.g_c), 2)
        self.flat = s <= np.percentile(_sub(s), 30)           # vùng phẳng của ảnh nội dung
        self.hf = _hf_mask(self.g_c.shape)
        self.P_c = _power(self.g_c)
        self.edge_c = _avg2(sobel(self.g_c))
        self.s_q = np.stack([np.quantile(_sub(style[..., c]), _Q) for c in range(3)])
        self.s_range = _range(self.g_s)
        self.s_colorful = _colorfulness(style)


_Q = np.linspace(0.05, 0.95, 19)


def _hf_mask(shape, cut=0.35):
    H, W = shape
    fy = np.fft.fftfreq(H)[:, None] * 2
    fx = np.fft.rfftfreq(W)[None, :] * 2
    return np.sqrt(fy ** 2 + fx ** 2) > cut


def _power(g):
    return np.abs(np.fft.rfft2(g - g.mean())) ** 2


def _range(g):
    s = _sub(g)
    return float(np.percentile(s, 99) - np.percentile(s, 1))


def _colorfulness(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


# ---------------------------------------------------------------- chỉ số numpy
def lap_detail(g):
    vals, x = [], g
    for _ in range(3):
        if min(x.shape) < 8:
            break
        vals.append(float(np.abs(_lap(x)).mean()))
        x = _avg2(x)
    return float(np.mean(vals))


def hf_retention(g, ref):
    return float(_power(g)[ref.hf].sum() / (ref.P_c[ref.hf].sum() + 1e-12))


def local_contrast(g, r=7):
    m = _box(g, r)
    v = np.maximum(_box(g * g, r) - m * m, 0)
    return float(np.sqrt(v).mean())


def flat_noise(g, ref):
    hp = g - _sep(g, np.array([1, 4, 6, 4, 1], np.float32) / 16)
    return float(hp[ref.flat].std())


def overshoot(raw):
    ex = np.maximum(-raw, 0) + np.maximum(raw - 1, 0)
    return float((ex > 0.01).mean() * 100)


def edge_corr(g, ref):
    a, b = _avg2(sobel(g)).ravel(), ref.edge_c.ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def ssim_cs(g, ref, c2=(0.03) ** 2):
    k = _gauss()
    x, y = g, ref.g_c
    mx, my = _sep(x, k), _sep(y, k)
    sx = np.maximum(_sep(x * x, k) - mx * mx, 0)
    sy = np.maximum(_sep(y * y, k) - my * my, 0)
    sxy = _sep(x * y, k) - mx * my
    return float(((2 * sxy + c2) / (sx + sy + c2)).mean())


def grid_ratio(g, periods=(8, 4)):
    vals = []
    for d, ax in ((np.abs(np.diff(g, axis=1)), 1), (np.abs(np.diff(g, axis=0)), 0)):
        idx = np.arange(d.shape[ax])
        for P in periods:
            on = np.where((idx + 1) % P == 0)[0]
            off = np.where((idx + 1) % P != 0)[0]
            if len(on) < 2 or len(off) < 2:
                continue
            vals.append(d.take(on, axis=ax).mean() / (d.take(off, axis=ax).mean() + 1e-8))
    return float(np.mean(vals)) if vals else 1.0


def color_wass(out, ref):
    q = np.stack([np.quantile(_sub(out[..., c]), _Q) for c in range(3)])
    return float(np.abs(q - ref.s_q).mean())


def numpy_metrics(out, raw, ref):
    """Tính 11 chỉ số numpy cho một ảnh đầu ra (out đã clamp, raw chưa clamp)."""
    g = luma(out).astype(np.float32)
    return dict(
        lap_detail=lap_detail(g),
        hf_ret=hf_retention(g, ref),
        local_contrast=local_contrast(g),
        grid=grid_ratio(g),
        flat_noise=flat_noise(g, ref),
        overshoot=overshoot(raw),
        edge_corr=edge_corr(g, ref),
        ssim_cs=ssim_cs(g, ref),
        color_wass=color_wass(out, ref),
        colorfulness=abs(_colorfulness(out) - ref.s_colorful),
        range_diff=abs(_range(g) - ref.s_range),
    )


# ---------------------------------------------------------------- tổng hợp
def aggregate(rows):
    """rows: [{pair, orig:{key:val}, new:{key:val}}] -> {key: {...}} theo REGISTRY."""
    agg = {}
    for m in REGISTRY:
        k = m["key"]
        o = np.array([r["orig"][k] for r in rows], np.float64)
        n = np.array([r["new"][k] for r in rows], np.float64)
        cmp_pairs = [compare(m, a, b) for a, b in zip(o, n)]
        mo, mn = float(o.mean()), float(n.mean())
        so, sn = score(m, mo), score(m, mn)
        rel = (sn - so) / (abs(so) + 1e-9) * 100.0
        agg[k] = dict(orig=mo, new=mn, wins=int(sum(c > 0 for c in cmp_pairs)),
                      losses=int(sum(c < 0 for c in cmp_pairs)), n=len(rows),
                      verdict=compare(m, mo, mn), rel=float(np.clip(rel, -100, 100)))
    return agg


def verdict_icon(v):
    return {1: "✅", -1: "❌", 0: "➖"}[v]
