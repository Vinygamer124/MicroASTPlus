import argparse, json, os, random, time, yaml, torch, torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from common import *
from adapter import Model

class Pairs(Dataset):
    def __init__(self, cdirs, sdirs, cfg):
        self.c = sum([list_images(d) for d in cdirs], [])
        self.s = sum([list_images(d) for d in sdirs], [])
        assert self.c and self.s, "Không có dữ liệu — chạy workflow Setup trước"
        self.cfg = cfg
    def __len__(self): return 10 ** 7
    def _get(self, path):
        for _ in range(5):
            try:
                im = Image.open(path).convert("RGB"); break
            except Exception:
                path = random.choice(self.c)
        cr = self.cfg["crop"]
        if random.random() < self.cfg.get("native_prob", 0.0):
            # crop ở độ phân giải GỐC: giữ nguyên chi tiết mịn, khớp lúc suy luận ảnh full-res
            tf = T.Compose([T.Resize(cr) if min(im.size) < cr else T.Lambda(lambda x: x),
                            T.RandomCrop(cr), T.RandomHorizontalFlip(), T.ToTensor()])
        else:
            r = random.randint(self.cfg["resize_min"], self.cfg["resize_max"])
            tf = T.Compose([T.Resize(r), T.RandomCrop(cr), T.RandomHorizontalFlip(), T.ToTensor()])
        return tf(im)
    def __getitem__(self, i):
        return self._get(random.choice(self.c)), self._get(random.choice(self.s))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="third_party/MicroAST")
    ap.add_argument("--start", required=True, help="thư mục trọng số khởi đầu")
    ap.add_argument("--orig", default="models_orig", help="MicroAST gốc (đóng băng) để neo màu")
    ap.add_argument("--ckpt", default=None, help="ckpt.pt để resume optimizer/step")
    ap.add_argument("--out", default="out/models")
    ap.add_argument("--minutes", type=float, required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--config", default="config.yml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))["train"]
    torch.manual_seed(a.round)
    torch.set_num_threads(os.cpu_count())
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    model = Model(a.repo, a.start, dev).train()
    vgg = VGGFeats().to(dev).eval()
    anchor = Model(a.repo, a.orig, dev).eval() if cfg.get("anchor_weight", 0) > 0 else None
    if anchor is not None:
        for p in anchor.parameters(): p.requires_grad = False
    lr = max(cfg["lr"] * cfg["lr_decay_per_round"] ** (a.round - 1), cfg.get("min_lr", 0.0))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    step = 0
    if a.ckpt and os.path.exists(a.ckpt):
        ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
        for n in ["content_encoder", "style_encoder", "modulator", "decoder"]:
            getattr(model, n).load_state_dict(ck[n])
        try: opt.load_state_dict(ck["opt"])
        except Exception: pass
        for g in opt.param_groups: g["lr"] = lr
        step = ck.get("step", 0)

    dl = DataLoader(Pairs(["data/coco", "data/div2k"], ["data/wikiart", "data/dtd"], cfg),
                    batch_size=cfg["batch_size"], num_workers=cfg["workers"])
    t0 = time.time(); last_save = t0; sums = {}; n = 0; start_step = step
    def save():
        model.save(a.out)
        ck = {k: getattr(model, k).state_dict() for k in ["content_encoder", "style_encoder", "modulator", "decoder"]}
        ck.update(opt=opt.state_dict(), step=step)
        torch.save(ck, os.path.join(os.path.dirname(a.out.rstrip("/")), "ckpt.pt"))
    os.makedirs(os.path.dirname(a.out.rstrip("/")), exist_ok=True)
    for c, s in dl:
        if time.time() - t0 > a.minutes * 60: break
        c, s = c.to(dev), s.to(dev)
        o = model.stylize(c, s)
        fo, fc, fs = vgg(o), vgg(c), vgg(s)
        lc = F.mse_loss(fo[3], fc[3].detach())
        ls = style_dist(fo, [x.detach() for x in fs])
        ld = detail_loss(o, c)
        oi = model.stylize(c, c)
        li = charbonnier(oi, c) + F.mse_loss(vgg(oi)[3], fc[3].detach()) + grad_l1(oi, c)
        lcol = color_loss(o, s)
        lg = gram_loss(fo, fs)
        if anchor is not None:
            with torch.no_grad(): ref_o = anchor.stylize(c, s)
            lan = lowfreq_anchor(o, ref_o)
            lh = hf_hinge_loss(o, ref_o, c)
        else:
            lan = lh = torch.zeros((), device=dev)
        loss = (cfg["content_weight"] * lc + cfg["style_weight"] * ls
                + cfg["identity_weight"] * li + cfg["detail_weight"] * ld
                + cfg.get("color_weight", 0) * lcol + cfg.get("anchor_weight", 0) * lan
                + cfg.get("hf_weight", 0) * lh + cfg.get("gram_weight", 0) * lg)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); step += 1; n += 1
        for k, v in dict(total=loss, content=lc, style=ls, identity=li, detail=ld, color=lcol, anchor=lan, hf=lh, gram=lg).items():
            sums[k] = sums.get(k, 0) + float(v)
        if step % 20 == 0:
            print(f"step {step} " + " ".join(f"{k}={v/n:.4f}" for k, v in sums.items()), flush=True)
        if time.time() - last_save > cfg["save_every_min"] * 60:
            save(); last_save = time.time()
    save()
    meta = dict(round=a.round, device=dev, minutes=a.minutes, steps_this_round=step - start_step,
                total_steps=step, lr=lr, batch_size=cfg["batch_size"], crop=cfg["crop"],
                params=model.n_params(), seconds=round(time.time() - t0),
                mean_losses={k: v / max(n, 1) for k, v in sums.items()},
                weights={k: cfg[k] for k in ["content_weight", "style_weight", "identity_weight", "detail_weight", "color_weight", "anchor_weight", "hf_weight", "gram_weight"]})
    json.dump(meta, open(os.path.join(os.path.dirname(a.out.rstrip("/")), "train_meta.json"), "w"), indent=2)
    print(meta)

if __name__ == "__main__":
    main()
