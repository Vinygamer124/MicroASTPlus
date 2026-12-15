"""Logic manual test thuần numpy/PIL (không cần torch): ghép cặp, xuất ảnh, báo cáo."""
import json, os
import numpy as np
from PIL import Image
import imgops as I
import metrics as M
import viz


def list_inputs(path):
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        return []
    return sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(I.EXTS))


def make_pairs(contents, styles, cap=24):
    """1 style -> dùng cho mọi nội dung; 1 nội dung -> mọi style; bằng nhau -> ghép theo thứ tự;
    còn lại -> mọi tổ hợp (tối đa cap)."""
    if len(styles) == 1: return [(c, styles[0]) for c in contents]
    if len(contents) == 1: return [(contents[0], s) for s in styles]
    if len(contents) == len(styles): return list(zip(contents, styles))
    return [(c, s) for c in contents for s in styles][:cap]


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def build_outputs(name, c, s, raw_o, raw_p, outdir, info, metrics_o=None, metrics_p=None, metric_side=0):
    """Ghi toàn bộ ảnh cho một cặp. Ảnh đầu ra model luôn ĐÚNG kích thước ảnh nội dung."""
    os.makedirs(outdir, exist_ok=True)
    H, W = c.shape[:2]
    assert raw_o.shape == c.shape and raw_p.shape == c.shape, "đầu ra phải bằng kích thước đầu vào"
    o, p = np.clip(raw_o, 0, 1), np.clip(raw_p, 0, 1)
    I.save_png(o, f"{outdir}/original_model.png")
    I.save_png(p, f"{outdir}/plus_model.png")
    # ghép cạnh nhau, độ phân giải gốc
    side = I.hstack([I.label_bar(I.to_pil(o), "MICROAST GOC", f"{W}x{H}"),
                     I.label_bar(I.to_pil(p), "MICROAST-PLUS", f"{W}x{H}")], gap=8)
    I.save_png(side, f"{outdir}/compare_side_by_side.png")
    st = I.letterbox(I.to_pil(s), (W, H))
    four = I.hstack([I.label_bar(I.to_pil(c), "NOI DUNG (goc)"), I.label_bar(st, "STYLE (chi de hien thi)"),
                     I.label_bar(I.to_pil(o), "MICROAST GOC"), I.label_bar(I.to_pil(p), "MICROAST-PLUS")], gap=8)
    I.save_png(four, f"{outdir}/compare_4up.png")
    I.save_png(I.diff_heatmap_full(o, p), f"{outdir}/diff_heatmap.png")
    I.save_jpg(I.detail_panel(c, o, p, 128), f"{outdir}/detail_crops.jpg", 95)
    I.save_jpg(I.diff_panel(o, p), f"{outdir}/diagnostics.jpg", 93)
    extra = [("Ghép cạnh nhau (gốc)", "compare_side_by_side.png"), ("4 cột", "compare_4up.png"),
             ("Heatmap chênh lệch", "diff_heatmap.png"), ("Crop 100%", "detail_crops.jpg"),
             ("Biên + FFT", "diagnostics.jpg"), ("Ảnh gốc model", "original_model.png"), ("Ảnh Plus", "plus_model.png")]
    if viz.chart_hist_color(o, p, s, f"{outdir}/color_histograms.png"):
        extra.append(("Histogram màu", "color_histograms.png"))
    item = dict(name=name, orig=f"{os.path.basename(outdir)}/original_model.png".replace("//", "/"),
                plus=f"{os.path.basename(outdir)}/plus_model.png", size=(W, H), info=info,
                extra=[(l, f"{os.path.basename(outdir)}/{f}") for l, f in extra], metric_rows=[])
    if metrics_o and metrics_p:
        for m in M.REGISTRY:
            vo, vp = metrics_o[m["key"]], metrics_p[m["key"]]
            item["metric_rows"].append((m["name"], f"{vo:{m['fmt']}}", f"{vp:{m['fmt']}}", M.verdict_icon(M.compare(m, vo, vp))))
        json.dump(dict(orig=metrics_o, plus=metrics_p, info=info, size=[W, H], metric_side=metric_side),
                  open(f"{outdir}/metrics.json", "w"), indent=2, ensure_ascii=False)
    return item


def write_report(items, root, meta_line):
    open(f"{root}/index.html", "w", encoding="utf-8").write(viz.manual_index_html(items))
    L = ["# Manual test — MicroAST gốc vs MicroAST-Plus", "", meta_line, "",
         "Ảnh model xuất ở **độ phân giải gốc của ảnh nội dung** (PNG không mất dữ liệu). Mở `index.html` để kéo slider so sánh.", ""]
    for it in items:
        w, h = it["size"]
        L += [f"## {it['name']} ({w}×{h})", "", f"{it['info']}", ""]
        if it["metric_rows"]:
            L += ["| Chỉ số | Gốc | Plus | |", "|---|---|---|---|"] + [f"| {a} | {o} | {p} | {i} |" for a, o, p, i in it["metric_rows"]]
            win = sum(r[3] == "✅" for r in it["metric_rows"]); lose = sum(r[3] == "❌" for r in it["metric_rows"])
            L += ["", f"**Plus tốt hơn {win} · kém hơn {lose} · ngang {len(it['metric_rows'])-win-lose}** (/{len(it['metric_rows'])} chỉ số)", ""]
        L += ["Tệp: " + ", ".join(f"`{f}`" for _, f in it["extra"]), ""]
    open(f"{root}/report_manual.md", "w", encoding="utf-8").write("\n".join(L))
