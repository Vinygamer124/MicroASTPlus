"""Đánh giá round: so sánh MicroAST gốc vs mới trên 16 chỉ số, 3 loại ảnh/cặp + biểu đồ tổng hợp,
report.md + metrics.csv, quyết định tiếp tục hay dừng (tiêu chí dừng giữ nguyên 3 chỉ số cũ)."""
import argparse, csv, json, os, yaml, torch
import numpy as np
from common import *
from adapter import Model
import imgops as I
import metrics as M
import suite, viz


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
    panels = ec.get("panels", ["panel", "detail", "diff"])
    meta = json.load(open(a.meta))
    state = json.load(open(a.state)) if os.path.exists(a.state) else dict(history=[])
    rnd = meta["round"]
    imgdir = os.path.join(a.out, "images"); os.makedirs(imgdir, exist_ok=True)
    torch.manual_seed(0)
    mo = Model(a.repo, a.orig).eval(); mn = Model(a.repo, a.new).eval(); vgg = VGGFeats().eval()
    cs = list_images("data/eval/content")[: ec["pairs"]]
    ss = list_images("data/eval/style")[: ec["pairs"]]
    rows = []
    with torch.no_grad():
        for i, (cp, sp) in enumerate(zip(cs, ss)):
            c = load_img(cp, ec["max_side"]); s = load_img(sp, ec["max_side"])
            ro, rn = mo.stylize(c, s), mn.stylize(c, s)          # chưa clamp
            ref = suite.Reference(vgg, c, s)
            rows.append(dict(pair=i + 1, orig=suite.all_metrics(vgg, ro, ref), new=suite.all_metrics(vgg, rn, ref)))
            cn, sn = t2n(c), t2n(s)
            on_, nn_ = t2n(ro.clamp(0, 1)), t2n(rn.clamp(0, 1))
            tag = f"{i+1:02d}"
            if "panel" in panels:
                st = I.letterbox(I.to_pil(sn), (cn.shape[1], cn.shape[0]))
                p = I.hstack([I.label_bar(I.to_pil(cn), "NOI DUNG"), I.label_bar(st, "STYLE"),
                              I.label_bar(I.to_pil(on_), "MICROAST GOC"), I.label_bar(I.to_pil(nn_), "MICROAST-PLUS")], gap=0)
                I.save_jpg(p, f"{imgdir}/pair_{tag}.jpg", 92)
            if "detail" in panels:
                I.save_jpg(I.detail_panel(cn, on_, nn_, ec.get("detail_crop", 128)), f"{imgdir}/detail_{tag}.jpg", 95)
            if "diff" in panels:
                I.save_jpg(I.diff_panel(on_, nn_), f"{imgdir}/diff_{tag}.jpg", 92)
    agg = M.aggregate(rows)
    ms = M.REGISTRY
    gain = float(np.mean([r["new"]["sharp"] / max(r["orig"]["sharp"], 1e-8) for r in rows]))
    art_delta = agg["art"]["new"] - agg["art"]["orig"]
    style_ratio = agg["style"]["new"] / max(agg["style"]["orig"], 1e-8)
    color_ratio = agg["color_wass"]["new"] / max(agg["color_wass"]["orig"], 1e-8)
    ok_gain, ok_art, ok_style = gain >= sc["target_sharp_gain"], art_delta <= sc["max_artifact_delta"], style_ratio <= sc["max_style_ratio"]
    ok_color = color_ratio <= sc.get("max_color_ratio", 9e9)
    need_sharp = sc.get("require_sharp", True)
    n_win = sum(v["verdict"] > 0 for v in agg.values()); n_lose = sum(v["verdict"] < 0 for v in agg.values())
    hist = state.get("history", []) + [dict(round=rnd, sharp_gain=gain, art_delta=art_delta, style_ratio=style_ratio,
                                            color_ratio=color_ratio, wins=n_win, losses=n_lose)]
    ratio = lambda k: agg[k]["new"] / max(agg[k]["orig"], 1e-8)
    # điểm tổng hợp, càng thấp càng tốt
    total = float(np.mean([style_ratio, color_ratio, ratio("flat_noise"), ratio("colorfulness"), 1 / max(gain, 1e-8)]))
    hist[-1]["score"] = total
    crit = [("độ nét", ok_gain or not need_sharp), ("artifact", ok_art), ("giữ style", ok_style), ("màu (ám màu)", ok_color)]
    done, reason = False, "chưa đạt: " + ", ".join(n for n, k in crit if not k)
    if all(k for _, k in crit): done, reason = True, "đạt đủ tiêu chí (" + ("nét, " if need_sharp else "") + "ít artifact AI, giữ style, không ám màu)"
    pat = sc["plateau_patience"]
    scores = [h["score"] for h in hist if "score" in h]
    if not done and pat and len(scores) > pat:
        if min(scores[-pat:]) > min(scores[:-pat]) * 0.99:
            done, reason = True, f"plateau: {pat} round liền điểm tổng hợp không tốt hơn 1%"
    if not done and sc["max_rounds"] and rnd >= sc["max_rounds"]:
        done, reason = True, "đạt max_rounds"
    state.update(history=hist, round=rnd, finished=done)
    os.makedirs(os.path.dirname(a.state), exist_ok=True)
    json.dump(state, open(a.state, "w"), indent=2, ensure_ascii=False)
    json.dump(dict(**{"continue": not done}, reason=reason), open(f"{a.out}/decision.json", "w"), ensure_ascii=False)

    # ---- biểu đồ tổng hợp (vào images/ để nằm trong report_images.zip)
    charts = []
    for fn, args_, name in [(viz.chart_scorecard, (agg,), "summary_scorecard.png"),
                            (viz.chart_distribution, (rows, sc), "summary_distribution.png"),
                            (viz.chart_history, (hist,), "summary_history.png")]:
        if fn(*args_, os.path.join(imgdir, name)): charts.append(name)

    # ---- CSV đầy đủ từng cặp
    with open(f"{a.out}/metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["pair"] + [f"{m['key']}_{s}" for m in ms for s in ("orig", "new")])
        for r in rows: w.writerow([r["pair"]] + [f"{r[s][m['key']]:.6g}" for m in ms for s in ("orig", "new")])

    ico = M.verdict_icon
    L = [f"# {cfgall['model_name']} — Báo cáo round {rnd}", "",
         f"- Thời lượng chọn: **{a.duration}** · thiết bị: {meta['device']} · thời gian train thực: {meta['seconds']}s",
         f"- Bước train round này: {meta['steps_this_round']} · tổng bước tích luỹ: {meta['total_steps']}",
         f"- lr: {meta['lr']:.2e} · batch: {meta['batch_size']} · crop: {meta['crop']} · tham số: {meta['params']:,}",
         f"- Trọng số loss: {meta['weights']}",
         f"- Loss TB: " + ", ".join(f"{k}={v:.4f}" for k, v in meta["mean_losses"].items()),
         "- Dữ liệu: COCO (subset) + DIV2K (nét cao) làm content; WikiArt (subset) + DTD (texture) làm style", "",
         f"## Tiêu chí dừng ({len(rows)} cặp)", "",
         "| Chỉ số | Gốc | Mới | Mục tiêu |", "|---|---|---|---|",
         f"| Độ nét (Sobel TB) | {agg['sharp']['orig']:.4f} | {agg['sharp']['new']:.4f} | gain ≥ {sc['target_sharp_gain']} (đang {gain:.3f}) {'✅' if ok_gain else '❌'} |",
         f"| Artifact tần số cao (log) | {agg['art']['orig']:.3f} | {agg['art']['new']:.3f} | Δ ≤ {sc['max_artifact_delta']} (đang {art_delta:+.3f}) {'✅' if ok_art else '❌'} |",
         f"| Khoảng cách style (VGG) | {agg['style']['orig']:.4f} | {agg['style']['new']:.4f} | tỉ lệ ≤ {sc['max_style_ratio']} (đang {style_ratio:.3f}) {'✅' if ok_style else '❌'} |",
         f"| Phân bố màu vs style (Wasserstein) | {agg['color_wass']['orig']:.4f} | {agg['color_wass']['new']:.4f} | tỉ lệ ≤ {sc.get('max_color_ratio')} (đang {color_ratio:.3f}) {'✅' if ok_color else '❌'} |",
         f"| (độ nét {'bắt buộc' if need_sharp else 'KHÔNG bắt buộc'}) | | | |", "",
         f"Điểm tổng hợp (thấp hơn = tốt): **{total:.4f}**", "",
         f"**Quyết định:** {'DỪNG — ' if done else 'TIẾP TỤC round sau — '}{reason}", "",
         f"## Bảng 16 chỉ số mở rộng — Plus tốt hơn {n_win} · kém hơn {n_lose} · ngang {len(ms)-n_win-n_lose}", "",
         "| Nhóm | Chỉ số | Hướng tốt | Gốc | Plus | Thắng/Thua (cặp) | KQ |", "|---|---|---|---|---|---|---|"]
    arrow = {"up": "cao hơn", "down": "thấp hơn", "near": "gần mục tiêu"}
    for g in M.GROUPS:
        for m in ms:
            if m["group"] != g: continue
            v = agg[m["key"]]
            L.append(f"| {g} | {m['name']} | {arrow[m['dir']]} | {v['orig']:{m['fmt']}} | {v['new']:{m['fmt']}} | {v['wins']}/{v['losses']} | {ico(v['verdict'])} |")
    L += ["", "> Chỉ số là proxy tự động, không thay được việc nhìn ảnh. Một chỉ số \"thắng\" chưa chắc đẹp hơn: ví dụ nhiều năng lượng tần số cao có thể là texture đẹp hoặc nhiễu — hãy đọc cùng nhóm *Artifact* và xem `detail_XX.jpg`.", "",
          "## Lịch sử round", "", "| Round | Sharp gain | Artifact Δ | Style ratio | Plus thắng/kém |", "|---|---|---|---|---|"]
    L += [f"| {h['round']} | {h['sharp_gain']:.3f} | {h['art_delta']:+.3f} | {h['style_ratio']:.3f} | {h.get('wins','-')}/{h.get('losses','-')} |" for h in hist]
    L += ["", "## Chi tiết từng cặp (3 chỉ số chính; đủ 16 chỉ số xem `metrics.csv`)", "",
          "| # | Nét gốc | Nét mới | Artifact gốc | Artifact mới | Style gốc | Style mới |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['pair']} | {r['orig']['sharp']:.4f} | {r['new']['sharp']:.4f} | {r['orig']['art']:.3f} | {r['new']['art']:.3f} | {r['orig']['style']:.4f} | {r['new']['style']:.4f} |" for r in rows]
    L += ["", "## Ảnh trong `report_images.zip` (thư mục `images/`)", "",
          "- `pair_XX.jpg` — NỘI DUNG | STYLE | MICROAST GỐC | MICROAST-PLUS (4 cột, có nhãn)",
          "- `detail_XX.jpg` — crop 100% phóng NEAREST: vùng nhiều biên nhất và vùng 2 model khác nhau nhất",
          "- `diff_XX.jpg` — bản đồ biên (gốc/Plus), |Plus−Gốc|, phổ FFT (gốc/Plus) để lộ lưới/răng cưa",
          ] + [f"- `{c}` — biểu đồ tổng hợp" for c in charts] + [""]
    open(f"{a.out}/report.md", "w").write("\n".join(L))
    print("\n".join(L[:24]))
    gh = os.environ.get("GITHUB_OUTPUT")
    if gh:
        open(gh, "a").write(f"continue={'false' if done else 'true'}\nround={rnd}\n")

if __name__ == "__main__":
    main()
