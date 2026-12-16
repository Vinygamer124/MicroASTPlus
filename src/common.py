import glob, os, random, torch, torch.nn as nn, torch.nn.functional as F
import torchvision, torchvision.transforms as T
from PIL import Image

EXT = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")

def list_images(d):
    out = []
    for e in EXT:
        out += glob.glob(os.path.join(d, "**", e), recursive=True)
    return sorted(out)

class VGGFeats(nn.Module):
    """VGG19 (ImageNet) relu1_1, relu2_1, relu3_1, relu4_1 — chỉ dùng để tính loss/metric."""
    def __init__(self):
        super().__init__()
        f = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features
        self.s = nn.ModuleList([f[:2], f[2:7], f[7:12], f[12:21]])
        for p in self.parameters(): p.requires_grad = False
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x):
        x = (x - self.m) / self.sd
        o = []
        for s in self.s:
            x = s(x); o.append(x)
        return o

def mean_std(f, eps=1e-5):
    b, c = f.shape[:2]
    v = f.view(b, c, -1)
    return v.mean(2), (v.var(2) + eps).sqrt()

def style_dist(fo, fs):
    t = 0.0
    for a, b in zip(fo, fs):
        ma, sa = mean_std(a); mb, sb = mean_std(b)
        t = t + F.mse_loss(ma, mb) + F.mse_loss(sa, sb)
    return t

def gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])

_SX = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
def sobel_mag(x):
    g = gray(x)
    gx = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="reflect"), _SX.to(x))
    gy = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="reflect"), _SX.transpose(2, 3).to(x))
    return (gx ** 2 + gy ** 2 + 1e-8).sqrt()

def detail_loss(out, content):
    """Phạt ảnh ra mềm hơn ảnh nội dung ở nhiều tỉ lệ (chống mờ)."""
    l = 0.0
    a, b = out, content
    for _ in range(3):
        l = l + F.l1_loss(sobel_mag(a), sobel_mag(b).detach())
        a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
    return l

def artifact_score(img):
    """log10(đỉnh phổ tần số cao / median) — cao = nhiều lưới/răng cưa nhân tạo."""
    g = gray(img)[0, 0]
    g = g - g.mean()
    f = torch.fft.fftshift(torch.fft.fft2(g)).abs()
    H, W = f.shape
    yy = torch.linspace(-1, 1, H).view(H, 1).expand(H, W)
    xx = torch.linspace(-1, 1, W).view(1, W).expand(H, W)
    hf = f[(yy ** 2 + xx ** 2).sqrt() > 0.35]
    return torch.log10(hf.max() / (hf.median() + 1e-8) + 1e-8).item()

def load_img(path, max_side=None):
    im = Image.open(path).convert("RGB")
    if max_side:
        s = max_side / max(im.size)
        if s < 1: im = im.resize((int(im.width * s) // 8 * 8, int(im.height * s) // 8 * 8), Image.LANCZOS)
        else: im = im.resize((im.width // 8 * 8, im.height // 8 * 8), Image.LANCZOS)
    return T.ToTensor()(im).unsqueeze(0)

def save_img(t, path):
    T.ToPILImage()(t[0].clamp(0, 1).cpu()).save(path)


def gram(f):
    b, c, h, w = f.shape
    v = f.view(b, c, h * w)
    return torch.bmm(v, v.transpose(1, 2)) / (c * h * w)


def t2n(t):
    """tensor (1,3,H,W) -> numpy HxWx3 float32."""
    return t[0].detach().float().permute(1, 2, 0).cpu().numpy()


def n2t(a, dev="cpu"):
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).contiguous().to(dev)


_QS = torch.linspace(0.02, 0.98, 25)
def color_loss(out, style):
    """Khớp phân bố màu toàn cục với style: trung bình/độ lệch chuẩn + phân vị từng kênh RGB (chống ám màu)."""
    b = out.shape[0]
    o, s = out.reshape(b, 3, -1), style.reshape(b, 3, -1)
    q = _QS.to(out)
    qo = torch.quantile(o[:, :, ::4], q, dim=2)
    qs = torch.quantile(s[:, :, ::4], q, dim=2)
    ms, ss = s.mean(2), s.std(2)
    return F.l1_loss(qo, qs.detach()) + F.l1_loss(o.mean(2), ms.detach()) + F.l1_loss(o.std(2), ss.detach())

def lowfreq_anchor(out, ref, k=16):
    """Giữ MÀU/ánh sáng tần số thấp giống model gốc (đã khớp style tốt), cho phép tự do ở chi tiết."""
    return F.l1_loss(F.avg_pool2d(out, k), F.avg_pool2d(ref, k).detach())


# ===================== v2: loss chống mất nét =====================
def lap_bands(x, n=3):
    """Tách ảnh thành n dải tần (Laplacian pyramid, bỏ dải thấp nhất)."""
    bands, cur = [], x
    for _ in range(n):
        low = F.avg_pool2d(cur, 2)
        up = F.interpolate(low, size=cur.shape[-2:], mode="bilinear", align_corners=False)
        bands.append(cur - up); cur = low
    return bands

def hf_hinge_loss(out, ref, content, pool=8, edge_thr=0.08, margin=1.0):
    """MỘT CHIỀU: chỉ phạt khi năng lượng chi tiết CỤC BỘ của out < ref (model gốc), ở từng dải tần.
    Chỉ tính ở vùng content có biên (mask) -> không học lại nhiễu ở vùng phẳng. Dùng sai số tương đối
    nên gradient không bị chìm so với style/identity."""
    w = (F.avg_pool2d(sobel_mag(content).detach(), pool) / edge_thr).clamp(0, 1)
    l = 0.0
    for bo, br in zip(lap_bands(out), lap_bands(ref.detach())):
        eo = F.avg_pool2d(bo.abs().mean(1, keepdim=True), pool)
        er = F.avg_pool2d(br.abs().mean(1, keepdim=True), pool)
        wi = F.interpolate(w, size=eo.shape[-2:], mode="bilinear", align_corners=False)
        l = l + (F.relu(margin * er - eo) / (er + 5e-3) * wi).mean()
    return l

def charbonnier(a, b):
    return ((a - b) ** 2 + 1e-6).sqrt().mean()

def grad_l1(a, b):
    dx = lambda t: t[..., :, 1:] - t[..., :, :-1]
    dy = lambda t: t[..., 1:, :] - t[..., :-1, :]
    return F.l1_loss(dx(a), dx(b).detach()) + F.l1_loss(dy(a), dy(b).detach())

def gram_loss(fo, fs, layers=(1, 2)):
    """Gram tương đối ở relu2_1/relu3_1 (chỉ số 'texture Gram' trong báo cáo đang thua gốc)."""
    t = 0.0
    for i in layers:
        go, gs = gram(fo[i]), gram(fs[i]).detach()
        t = t + F.mse_loss(go, gs) / (gs.pow(2).mean() + 1e-8)
    return t
