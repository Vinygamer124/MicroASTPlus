"""
Lớp nối duy nhất giữa dự án này và code MicroAST gốc (EndyWon/MicroAST).
Nếu API của MicroAST khác, CHỈ cần sửa file này (Model.stylize / _build).
Giả định (theo test.py của MicroAST):
  net.Encoder(), net.Modulator(), net.Decoder()
  content_f = content_encoder(c); style_f = style_encoder(s)
  params = modulator(style_f); out = decoder(content_f, params)  -> ảnh [0,1]
Trọng số tìm theo tên file chứa: content_encoder / style_encoder / modulator / decoder.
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
    sd = torch.load(path, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
    return sd

class Model(nn.Module):
    def __init__(self, repo, models_dir, device="cpu"):
        super().__init__()
        sys.path.insert(0, repo)
        import net  # từ third_party/MicroAST
        self.content_encoder = net.Encoder()
        self.style_encoder = net.Encoder()
        self.modulator = net.Modulator()
        self.decoder = net.Decoder()
        for n in PARTS:
            getattr(self, n).load_state_dict(_load_sd(_find(models_dir, n), device))
        self.to(device)

    def stylize(self, c, s):
        cf = self.content_encoder(c)
        sf = self.style_encoder(s)
        params = self.modulator(sf)
        return self.decoder(cf, params)

    forward = stylize

    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        for n in PARTS:
            torch.save(getattr(self, n).state_dict(), os.path.join(out_dir, f"{n}.pth"))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
