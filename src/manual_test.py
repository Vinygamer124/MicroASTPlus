"""Manual test: ảnh nội dung + ảnh style do BẠN upload -> chạy MicroAST gốc và MicroAST-Plus
ở ĐỘ PHÂN GIẢI GỐC, xuất từng bản riêng + bản ghép so sánh + chỉ số 16 yếu tố."""
import argparse, os, time, yaml, torch
import numpy as np
from common import VGGFeats, n2t, t2n
from adapter import Model
import imgops as I
import suite, manual_lib as L


def runner(model, style_t, alpha, dev):
    def run(arr):
        with torch.no_grad():
            o = model.stylize(n2t(np.ascontiguousarray(arr), dev), style_t, alpha)
        return o[0].float().permute(1, 2, 0).cpu().numpy()
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="third_party/MicroAST")
    ap.add_argument("--orig", default="models_orig")
    ap.add_argument("--plus", default="state/models")
    ap.add_argument("--content", default="manual_test/content")
    ap.add_argument("--style", default="manual_test/style")
    ap.add_argument("--out", default="out/manual")
    ap.add_argument("--config", default="config.yml")
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--weights_label", default="latest")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))["manual"]
    alpha = a.alpha if a.alpha is not None else cfg["alpha"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count())
    cs, ss = L.list_inputs(a.content), L.list_inputs(a.style)
    if not cs or not ss:
        raise SystemExit("Thiếu ảnh: đặt ảnh nội dung vào manual_test/content/ và ảnh style vào manual_test/style/ (hoặc nhập URL).")
    pairs = L.make_pairs(cs, ss)
    os.makedirs(a.out, exist_ok=True)
    mo, mp = Model(a.repo, a.orig, dev).eval(), Model(a.repo, a.plus, dev).eval()
    vgg = VGGFeats().to(dev).eval()
    items = []
    for cp, sp in pairs:
        name = f"{L.stem(cp)}__{L.stem(sp)}"
        t0 = time.time()
        c, s = I.load_native(cp), I.crop_to_multiple(I.load_native(sp), cfg["multiple"])
        s_t = n2t(s, dev)
        kw = dict(multiple=cfg["multiple"], max_pixels=cfg["max_pixels"], tile=cfg["tile"], overlap=cfg["overlap"])
        raw_o, io = I.stylize_native(runner(mo, s_t, alpha, dev), c, **kw)
        raw_p, ip = I.stylize_native(runner(mp, s_t, alpha, dev), c, **kw)
        ref = suite.Reference(vgg, n2t(c, dev), s_t, cfg["metric_side"])
        m_o = suite.all_metrics(vgg, n2t(raw_o, dev), ref)
        m_p = suite.all_metrics(vgg, n2t(raw_p, dev), ref)
        info = (f"alpha={alpha} · weights Plus: {a.weights_label} · thiết bị: {dev} · "
                f"{'chạy theo ô ' + str(ip['tiles']) + ' (tile ' + str(ip['tile']) + ', chồng ' + str(ip['overlap']) + ')' if ip['tiled'] else 'chạy nguyên ảnh'}"
                f" · style {s.shape[1]}x{s.shape[0]} (native) · {time.time()-t0:.0f}s")
        items.append(L.build_outputs(name, c, s, raw_o, raw_p, os.path.join(a.out, name), info, m_o, m_p, cfg["metric_side"]))
        print("xong", name, flush=True)
    L.write_report(items, a.out, f"- Số cặp: {len(items)} · alpha {alpha} · chỉ số VGG tính trên bản ≤{cfg['metric_side']}px, các chỉ số còn lại ở độ phân giải gốc")

if __name__ == "__main__":
    main()
