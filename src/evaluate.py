"""Đánh giá round: 20 ảnh so sánh MicroAST gốc vs mới, report.md, quyết định tiếp tục hay dừng."""
import argparse, json, os, yaml, torch
from PIL import Image
from common import *
from adapter import Model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="third_party/MicroAST")
    ap.add_argument("--orig", default="models_orig")
    ap.add_argument("--new", default="out/models")
    ap.add_argument("--out", default="out/report")
    ap.add_argument("--state", default="state/state.json")
    ap.add_argument("--meta", default="out/train_meta.json")
    ap.add_argument("--config", default="config.yml")
    ap.add_argument("--duration", default="?")
    a = ap.parse_args()
    cfgall = yaml.safe_load(open(a.config)); ec, sc = cfgall["eval"], cfgall["stop"]
    meta = json.load(open(a.meta))
    state = json.load(open(a.state)) if os.path.exists(a.state) else dict(history=[])
    rnd = meta["round"]
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    torch.manual_seed(0)
    mo = Model(a.repo, a.orig).eval(); mn = Model(a.repo, a.new).eval(); vgg = VGGFeats().eval()
    cs = list_images("data/eval/content")[: ec["pairs"]]
    ss = list_images("data/eval/style")[: ec["pairs"]]
    rows = []
    with torch.no_grad():
        for i, (cp, sp) in enumerate(zip(cs, ss)):
            c = load_img(cp, ec["max_side"]); s = load_img(sp, ec["max_side"])
            oo, on = mo.stylize(c, s).clamp(0, 1), mn.stylize(c, s).clamp(0, 1)
            fs = vgg(s)
            r = dict(pair=i + 1,
                     sharp_orig=sobel_mag(oo).mean().item(), sharp_new=sobel_mag(on).mean().item(),
                     art_orig=artifact_score(oo), art_new=artifact_score(on),
                     style_orig=float(style_dist(vgg(oo), fs)), style_new=float(style_dist(vgg(on), fs)))
            rows.append(r)
            thumb = F.interpolate(s, size=c.shape[2:], mode="bilinear") if False else torch.nn.functional.interpolate(s, size=c.shape[2:], mode="bilinear", align_corners=False)
            panel = torch.cat([c, thumb, oo, on], dim=3)
            save_img(panel, f"{a.out}/images/pair_{i+1:02d}.jpg")
    m = lambda k: sum(r[k] for r in rows) / len(rows)
    gain = sum(r["sharp_new"] / max(r["sharp_orig"], 1e-8) for r in rows) / len(rows)
    art_delta = m("art_new") - m("art_orig")
    style_ratio = m("style_new") / max(m("style_orig"), 1e-8)
    ok_gain, ok_art, ok_style = gain >= sc["target_sharp_gain"], art_delta <= sc["max_artifact_delta"], style_ratio <= sc["max_style_ratio"]
    hist = state.get("history", []) + [dict(round=rnd, sharp_gain=gain, art_delta=art_delta, style_ratio=style_ratio)]
    done, reason = False, "chưa đạt: " + ", ".join(n for n, k in [("độ nét", ok_gain), ("artifact", ok_art), ("giữ style", ok_style)] if not k)
    if ok_gain and ok_art and ok_style: done, reason = True, "đạt đủ 3 tiêu chí (nét, ít artifact AI, giữ style)"
    pat = sc["plateau_patience"]
    if not done and pat and len(hist) > pat:
        base = hist[-pat - 1]["sharp_gain"]
        if max(h["sharp_gain"] for h in hist[-pat:]) < base * 1.02:
            done, reason = True, f"plateau: {pat} round liền không tiến bộ >2%"
    if not done and sc["max_rounds"] and rnd >= sc["max_rounds"]:
        done, reason = True, "đạt max_rounds"
    state.update(history=hist, round=rnd, finished=done)
    os.makedirs(os.path.dirname(a.state), exist_ok=True)
    json.dump(state, open(a.state, "w"), indent=2, ensure_ascii=False)
    json.dump(dict(**{"continue": not done}, reason=reason), open(f"{a.out}/decision.json", "w"), ensure_ascii=False)

    L = [f"# {cfgall['model_name']} — Báo cáo round {rnd}", "",
         f"- Thời lượng chọn: **{a.duration}** · thiết bị: {meta['device']} · thời gian train thực: {meta['seconds']}s",
         f"- Bước train round này: {meta['steps_this_round']} · tổng bước tích luỹ: {meta['total_steps']}",
         f"- lr: {meta['lr']:.2e} · batch: {meta['batch_size']} · crop: {meta['crop']} · tham số: {meta['params']:,}",
         f"- Trọng số loss: {meta['weights']}",
         f"- Loss TB: " + ", ".join(f"{k}={v:.4f}" for k, v in meta["mean_losses"].items()),
         "- Dữ liệu: COCO (subset) + DIV2K (nét cao) làm content; WikiArt (subset) + DTD (texture) làm style", "",
         "## Chỉ số (20 cặp, MicroAST gốc vs mới)", "",
         "| Chỉ số | Gốc | Mới | Mục tiêu |", "|---|---|---|---|",
         f"| Độ nét (Sobel TB) | {m('sharp_orig'):.4f} | {m('sharp_new'):.4f} | gain ≥ {sc['target_sharp_gain']} (đang {gain:.3f}) {'✅' if ok_gain else '❌'} |",
         f"| Artifact tần số cao (log) | {m('art_orig'):.3f} | {m('art_new'):.3f} | Δ ≤ {sc['max_artifact_delta']} (đang {art_delta:+.3f}) {'✅' if ok_art else '❌'} |",
         f"| Khoảng cách style (VGG) | {m('style_orig'):.4f} | {m('style_new'):.4f} | tỉ lệ ≤ {sc['max_style_ratio']} (đang {style_ratio:.3f}) {'✅' if ok_style else '❌'} |", "",
         f"**Quyết định:** {'DỪNG — ' if done else 'TIẾP TỤC round sau — '}{reason}", "",
         "> Các chỉ số là proxy tự động (độ nét + phổ tần số + khoảng cách style), không thay được việc nhìn ảnh.", "",
         "## Lịch sử round", "", "| Round | Sharp gain | Artifact Δ | Style ratio |", "|---|---|---|---|"]
    L += [f"| {h['round']} | {h['sharp_gain']:.3f} | {h['art_delta']:+.3f} | {h['style_ratio']:.3f} |" for h in hist]
    L += ["", "## Chi tiết từng cặp", "", "| # | Nét gốc | Nét mới | Artifact gốc | Artifact mới | Style gốc | Style mới |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['pair']} | {r['sharp_orig']:.4f} | {r['sharp_new']:.4f} | {r['art_orig']:.3f} | {r['art_new']:.3f} | {r['style_orig']:.4f} | {r['style_new']:.4f} |" for r in rows]
    L += ["", "## 20 ảnh so sánh (nội dung | style | MicroAST gốc | MicroAST-Plus)", "", "Xem thư mục `images/` trong gói báo cáo (pair_01.jpg … pair_20.jpg, mỗi ảnh gồm 4 cột như trên).", ""]
    open(f"{a.out}/report.md", "w").write("\n".join(L))
    print("\n".join(L[:20]))
    gh = os.environ.get("GITHUB_OUTPUT")
    if gh:
        open(gh, "a").write(f"continue={'false' if done else 'true'}\nround={rnd}\n")

if __name__ == "__main__":
    main()
