"""Cầu nối torch: tính 5 chỉ số cần torch/VGG + 11 chỉ số numpy cho một ảnh đầu ra."""
import torch, torch.nn.functional as F
from common import sobel_mag, artifact_score, style_dist, gram, t2n
import metrics as M


def _fit(x, side):
    if not side:
        return x
    s = side / max(x.shape[2:])
    if s >= 1:
        return x
    size = (max(8, int(x.shape[2] * s)), max(8, int(x.shape[3] * s)))
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)


class Reference:
    """Đặc trưng cố định của (nội dung, style) — tính 1 lần, dùng cho cả 2 model."""

    def __init__(self, vgg, c, s, side=0):
        self.c, self.s, self.side = c, s, side
        with torch.no_grad():
            self.fc = vgg(_fit(c, side))
            self.fs = vgg(_fit(s, side))
        self.np_ref = M.Ref(t2n(c), t2n(s))


def all_metrics(vgg, raw, ref):
    """raw: tensor đầu ra CHƯA clamp (1,3,H,W). Trả dict đủ 16 khoá."""
    out = raw.clamp(0, 1)
    with torch.no_grad():
        r = dict(sharp=sobel_mag(out).mean().item(), art=artifact_score(out))
        fo = vgg(_fit(out, ref.side))
        r["style"] = float(style_dist(fo, ref.fs))
        r["content_dist"] = float(F.mse_loss(fo[3], ref.fc[3]))
        r["gram"] = float(sum(F.mse_loss(gram(fo[i]), gram(ref.fs[i])) for i in (1, 2)))
    r.update(M.numpy_metrics(t2n(out), t2n(raw), ref.np_ref))
    return r
