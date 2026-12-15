"""
Xử lý ảnh THUẦN numpy + PIL (không cần torch) để dễ kiểm thử.

Nguyên tắc "không giảm độ phân giải":
  * Ảnh nội dung được đọc ở kích thước gốc (có xoay theo EXIF), KHÔNG resize.
  * Nếu kích thước chưa chia hết cho `multiple` (mặc định 8) thì đệm (reflect) bên phải/dưới
    rồi CẮT LẠI đúng kích thước gốc sau khi chạy model -> đầu ra luôn đúng WxH của đầu vào.
  * Ảnh quá lớn (vượt max_pixels) được chạy theo ô (tile) có chồng lấp + trộn mượt, vẫn ở độ
    phân giải gốc.
  * Chỉ ảnh CHẨN ĐOÁN (phổ FFT, bản đồ biên) mới cắt vùng giữa tối đa 1024px — vẫn là pixel gốc.
"""
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont

EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


# ---------- đọc / ghi ----------
def load_native(path):
    """Đọc ảnh ở độ phân giải gốc -> float32 HxWx3 trong [0,1]."""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    return np.asarray(im, dtype=np.float32) / 255.0


def to_u8(a):
    return (np.clip(a, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def to_pil(a):
    return Image.fromarray(to_u8(a))


def save_png(a_or_pil, path):
    im = a_or_pil if isinstance(a_or_pil, Image.Image) else to_pil(a_or_pil)
    im.save(path, format="PNG", compress_level=3)


def save_jpg(a_or_pil, path, q=93):
    im = a_or_pil if isinstance(a_or_pil, Image.Image) else to_pil(a_or_pil)
    im.save(path, format="JPEG", quality=q, subsampling=0)


# ---------- đệm / cắt / tile ----------
def pad_to_multiple(a, m=8):
    H, W = a.shape[:2]
    ph, pw = (-H) % m, (-W) % m
    if ph == 0 and pw == 0:
        return a
    mode = "reflect" if min(H, W) > 1 else "edge"
    return np.pad(a, ((0, ph), (0, pw), (0, 0)), mode=mode)


def crop_to_multiple(a, m=8):
    """Dùng cho ảnh STYLE: cắt tối đa m-1 px mép (không resize)."""
    H, W = a.shape[:2]
    return a[: max(H // m * m, m), : max(W // m * m, m)]


def _starts(n, tile, step):
    if n <= tile:
        return [0]
    return sorted(set(list(range(0, n - tile, step)) + [n - tile]))


def _ramp_weight(h, w, top, bottom, left, right, ov):
    wy = np.ones(h, np.float32)
    wx = np.ones(w, np.float32)

    def ramp(n):
        k = min(ov, n)
        return np.linspace(0, 1, k + 2, dtype=np.float32)[1:-1] if k > 0 else np.ones(0, np.float32)

    if top and ov > 0:
        r = ramp(h); wy[: len(r)] = r
    if bottom and ov > 0:
        r = ramp(h); wy[h - len(r):] = np.minimum(wy[h - len(r):], r[::-1])
    if left and ov > 0:
        r = ramp(w); wx[: len(r)] = r
    if right and ov > 0:
        r = ramp(w); wx[w - len(r):] = np.minimum(wx[w - len(r):], r[::-1])
    return np.maximum(np.outer(wy, wx), 1e-3)[..., None]


def stylize_native(run_fn, content, multiple=8, max_pixels=8_000_000, tile=1024, overlap=128,
                   force_tile=False):
    """
    run_fn(arr HxWx3 float32 đã chia hết `multiple`) -> arr cùng kích thước (chưa clamp).
    Trả (out HxWx3 đúng kích thước content, info).
    """
    H, W = content.shape[:2]
    use_tile = force_tile or (max_pixels and H * W > max_pixels)
    if not use_tile:
        padded = pad_to_multiple(content, multiple)
        o = run_fn(padded)
        if o.shape != padded.shape:
            raise RuntimeError(
                f"Model trả kích thước {o.shape[:2]} khác đầu vào {padded.shape[:2]}; "
                f"thử tăng --multiple (16/32).")
        return o[:H, :W], dict(tiled=False, tiles=1, padded=(padded.shape[0], padded.shape[1]))
    tile = max(multiple * 8, tile // multiple * multiple)
    overlap = min(overlap // multiple * multiple, tile // 2)
    step = tile - overlap
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W, 1), np.float32)
    n = 0
    for y0 in _starts(H, tile, step):
        for x0 in _starts(W, tile, step):
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            patch = content[y0:y1, x0:x1]
            ph = pad_to_multiple(patch, multiple)
            o = run_fn(ph)
            if o.shape != ph.shape:
                raise RuntimeError("Model trả kích thước khác đầu vào khi chạy theo ô.")
            o = o[: y1 - y0, : x1 - x0]
            w = _ramp_weight(y1 - y0, x1 - x0, y0 > 0, y1 < H, x0 > 0, x1 < W, overlap)
            acc[y0:y1, x0:x1] += o * w
            wsum[y0:y1, x0:x1] += w
            n += 1
    return acc / wsum, dict(tiled=True, tiles=n, tile=tile, overlap=overlap, padded=(H, W))


# ---------- nhãn / ghép panel ----------
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow cũ
        return ImageFont.load_default()


def label_bar(img, text, sub=None):
    """Thêm thanh nhãn (ASCII) phía trên ảnh PIL."""
    fs = int(np.clip(img.width // 28, 14, 56))
    bar = int(fs * 1.9)
    out = Image.new("RGB", (img.width, img.height + bar), (24, 24, 28))
    out.paste(img, (0, bar))
    d = ImageDraw.Draw(out)
    f = _font(fs)
    msg = text if not sub else f"{text}  |  {sub}"
    try:
        d.text((fs // 2, bar // 2), msg, fill=(240, 240, 240), font=f, anchor="lm")
    except Exception:
        d.text((fs // 2, 2), msg, fill=(240, 240, 240), font=f)
    return out


def hstack(imgs, gap=6, bg=(24, 24, 28)):
    h = max(i.height for i in imgs)
    w = sum(i.width for i in imgs) + gap * (len(imgs) - 1)
    out = Image.new("RGB", (w, h), bg)
    x = 0
    for i in imgs:
        out.paste(i, (x, 0)); x += i.width + gap
    return out


def vstack(imgs, gap=6, bg=(24, 24, 28)):
    w = max(i.width for i in imgs)
    h = sum(i.height for i in imgs) + gap * (len(imgs) - 1)
    out = Image.new("RGB", (w, h), bg)
    y = 0
    for i in imgs:
        out.paste(i, (0, y)); y += i.height + gap
    return out


def letterbox(img, size, bg=(70, 70, 74)):
    """Chỉ để HIỂN THỊ trong panel: vừa khít vào size (w,h), giữ tỉ lệ, đệm nền."""
    w, h = size
    s = min(w / img.width, h / img.height)
    nw, nh = max(1, round(img.width * s)), max(1, round(img.height * s))
    out = Image.new("RGB", (w, h), bg)
    out.paste(img.resize((nw, nh), Image.LANCZOS), ((w - nw) // 2, (h - nh) // 2))
    return out


# ---------- bản đồ chẩn đoán ----------
_CM = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], np.float32)
_CMX = np.array([0, .25, .5, .75, 1.0], np.float32)


def heat(x01):
    """2D [0,1] -> RGB float [0,1] (bảng màu kiểu inferno)."""
    x = np.clip(x01, 0, 1)
    return np.stack([np.interp(x, _CMX, _CM[:, c]) for c in range(3)], -1).astype(np.float32) / 255.0


def luma(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def sobel(g):
    p = np.pad(g, 1, mode="reflect")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return np.sqrt(gx * gx + gy * gy + 1e-12)


def center_crop(a, size=1024):
    H, W = a.shape[:2]
    h, w = min(H, size), min(W, size)
    y, x = (H - h) // 2, (W - w) // 2
    return a[y:y + h, x:x + w]


def spectrum_log(a, size=1024):
    """log-phổ biên độ (fftshift) của luma, vùng giữa tối đa size×size, cửa sổ Hann."""
    g = luma(center_crop(a, size)).astype(np.float64)
    g = g - g.mean()
    g = g * np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    return np.log10(1.0 + np.abs(np.fft.fftshift(np.fft.fft2(g)))).astype(np.float32)


def _integral(x):
    c = np.cumsum(np.cumsum(x.astype(np.float64), 0), 1)
    return np.pad(c, ((1, 0), (1, 0)))


def best_window(score, size):
    """Tọa độ (y,x) cửa sổ size×size có tổng score lớn nhất."""
    H, W = score.shape
    size = min(size, H, W)
    I = _integral(score)
    s = I[size:, size:] - I[:-size, size:] - I[size:, :-size] + I[:-size, :-size]
    y, x = np.unravel_index(np.argmax(s), s.shape)
    return int(y), int(x), size


def crop_row(arrs, labels, y, x, size, scale):
    tiles = []
    for a, lb in zip(arrs, labels):
        c = to_pil(a[y:y + size, x:x + size]).resize((size * scale, size * scale), Image.NEAREST)
        tiles.append(label_bar(c, lb))
    return hstack(tiles, gap=4)


def detail_panel(content, orig, plus, size=128, target_w=1500):
    """2 hàng crop 100% phóng NEAREST: (1) vùng nhiều biên nhất (2) vùng 2 model khác nhau nhất."""
    H, W = content.shape[:2]
    size = min(size, H, W)
    scale = max(1, int(target_w // (3 * size + 8)))
    scale = min(scale, 6)
    y1, x1, size = best_window(sobel(luma(content)), size)
    diff = np.abs(plus - orig).mean(-1)
    y2, x2, _ = best_window(diff, size)
    names = ["NOI DUNG", "MODEL GOC", "MODEL PLUS"]
    r1 = crop_row([content, orig, plus], [f"{n} (vung nhieu bien)" if i == 0 else n for i, n in enumerate(names)],
                  y1, x1, size, scale)
    r2 = crop_row([content, orig, plus], [f"{n} (vung khac nhau nhat)" if i == 0 else n for i, n in enumerate(names)],
                  y2, x2, size, scale)
    return vstack([r1, r2], gap=8)


def diff_panel(orig, plus, size=1024):
    """[biên GỐC | biên PLUS | |Plus−Gốc| | FFT GỐC | FFT PLUS] trên vùng giữa (pixel gốc, không resize)."""
    o, p = center_crop(orig, size), center_crop(plus, size)
    eo, ep = sobel(luma(o)), sobel(luma(p))
    v = float(np.percentile(np.concatenate([eo.ravel()[::7], ep.ravel()[::7]]), 99.5)) + 1e-8
    d = np.abs(p - o).mean(-1)
    dv = float(np.percentile(d.ravel()[::7], 99.5)) + 1e-8
    so, sp = spectrum_log(o, size), spectrum_log(p, size)
    sv = float(max(np.percentile(so, 99.8), np.percentile(sp, 99.8))) + 1e-8
    tiles = [
        label_bar(to_pil(heat(eo / v)), "BIEN - MODEL GOC"),
        label_bar(to_pil(heat(ep / v)), "BIEN - MODEL PLUS"),
        label_bar(to_pil(heat(d / dv)), "|PLUS - GOC|"),
        label_bar(to_pil(heat(so / sv)), "FFT - MODEL GOC"),
        label_bar(to_pil(heat(sp / sv)), "FFT - MODEL PLUS"),
    ]
    return hstack(tiles, gap=4)


def diff_heatmap_full(orig, plus):
    """|Plus−Gốc| ở độ phân giải gốc, heatmap (chuẩn hoá theo p99.5)."""
    d = np.abs(plus - orig).mean(-1)
    v = float(np.percentile(d.ravel()[::5], 99.5)) + 1e-8
    return heat(d / v)
