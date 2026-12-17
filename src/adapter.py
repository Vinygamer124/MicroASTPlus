"""
Lớp nối duy nhất giữa dự án này và code MicroAST gốc (EndyWon/MicroAST).
Nếu API của MicroAST khác, CHỈ cần sửa file này (Model.stylize / _build).
Theo test_microAST.py của MicroAST (đã đối chiếu):
  import net_microAST as net
  net.Encoder() x2, net.Modulator(), net.Decoder()
  net.TestNet(content_encoder, style_encoder, modulator, decoder)(content, style, alpha)
Trọng số: models/{content_encoder,style_encoder,modulator,decoder}_iter_160000.pth.tar
"""
import glob, os, sys, torch, torch.nn as nn

PARTS = ["content_encoder", "style_encoder", "modulator", "decoder"]

def _find(models_dir, name):
    c = [p for p in glob.glob(os.path.join(models_dir, "**", "*"), recursive=True)
         if os.path.isfile(p) and name in os.path.basename(p) and
         p.endswith((".pth", ".tar", ".pt", ".pth.tar"))]
    if not c:
        raise FileNotFoundError(f"Không thấy trọng số '{name}' trong {models_dir}")
    return sorted(c)[-1]  # ưu tiên iter lớn nhất theo tên

def _load_sd(path, device):
    # Trọng số gốc MicroAST lưu định dạng cũ (trước PyTorch 1.6) -> cần weights_only=False.
    # Chỉ dùng cho file tin cậy (tải từ repo/model của chính dự án).
    try:
        sd = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch cũ chưa có tham số weights_only
        sd = torch.load(path, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
    return sd

class Model(nn.Module):
    def __init__(self, repo, models_dir, device="cpu"):
        super().__init__()
        sys.path.insert(0, repo)
        import net_microAST as net  # từ third_party/MicroAST
        self.content_encoder = net.Encoder()
        self.style_encoder = net.Encoder()
        self.modulator = net.Modulator()
        self.decoder = net.Decoder()
        for n in PARTS:
            getattr(self, n).load_state_dict(_load_sd(_find(models_dir, n), device))
        self.testnet = net.TestNet(self.content_encoder, self.style_encoder, self.modulator, self.decoder)
        self.to(device)

    def stylize(self, c, s, alpha=1.0):
        return self.testnet(c, s, alpha)

    forward = stylize

    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        for n in PARTS:
            torch.save(getattr(self, n).state_dict(), os.path.join(out_dir, f"{n}.pth"))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
