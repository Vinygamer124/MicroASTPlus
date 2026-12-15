"""Biểu đồ tổng hợp cho report + trang HTML so sánh (slider) cho manual test."""
import html
import numpy as np
import metrics as M

GCOL = {"Chi tiết & độ nét": "#2a9d8f", "Artifact kiểu AI": "#e76f51",
        "Giữ nội dung": "#457b9d", "Khớp style": "#9b5de5"}


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception as e:  # matplotlib không có -> bỏ qua biểu đồ
        print("Bỏ qua biểu đồ (thiếu matplotlib):", e)
        return None


def chart_scorecard(agg, path):
    plt = _plt()
    if plt is None:
        return False
    ms = M.REGISTRY
    names = [m["short"] for m in ms][::-1]
    cols = [GCOL[m["group"]] for m in ms][::-1]
    win = [100.0 * agg[m["key"]]["wins"] / max(agg[m["key"]]["n"], 1) for m in ms][::-1]
    rel = [agg[m["key"]]["rel"] for m in ms][::-1]
    fig, ax = plt.subplots(1, 2, figsize=(13, 7.5), sharey=True)
    y = np.arange(len(ms))
    ax[0].barh(y, win, color=cols)
    ax[0].axvline(50, color="k", ls="--", lw=1)
    ax[0].set_xlim(0, 100); ax[0].set_yticks(y); ax[0].set_yticklabels(names)
    ax[0].set_title("Tỉ lệ cặp ảnh mà Plus TỐT HƠN gốc (%)")
    for i, v in enumerate(win):
        ax[0].text(min(v + 1, 92), i, f"{v:.0f}", va="center", fontsize=8)
    ax[1].barh(y, rel, color=["#2a9d8f" if r >= 0 else "#d62828" for r in rel])
    ax[1].axvline(0, color="k", lw=1)
    ax[1].set_xlim(-100, 100)
    ax[1].set_title("Cải thiện trung bình của Plus so với gốc (%, + = tốt hơn)")
    for i, v in enumerate(rel):
        ax[1].text(v + (2 if v >= 0 else -2), i, f"{v:+.0f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GCOL.values()]
    fig.legend(handles, list(GCOL), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=130); plt.close(fig)
    return True


def chart_distribution(rows, stop, path):
    """Phân bố theo từng cặp cho 3 tiêu chí dừng, kèm đường ngưỡng."""
    plt = _plt()
    if plt is None:
        return False
    sharp = [r["new"]["sharp"] / max(r["orig"]["sharp"], 1e-8) for r in rows]
    art = [r["new"]["art"] - r["orig"]["art"] for r in rows]
    sty = [r["new"]["style"] / max(r["orig"]["style"], 1e-8) for r in rows]
    spec = [("Độ nét: Plus/gốc (≥ ngưỡng là đạt)", sharp, stop["target_sharp_gain"], "ge"),
            ("Artifact: Plus−gốc (≤ ngưỡng là đạt)", art, stop["max_artifact_delta"], "le"),
            ("Style: Plus/gốc (≤ ngưỡng là đạt)", sty, stop["max_style_ratio"], "le")]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for a, (t, v, th, mode) in zip(ax, spec):
        x = np.arange(1, len(v) + 1)
        ok = [(e >= th) if mode == "ge" else (e <= th) for e in v]
        a.bar(x, v, color=["#2a9d8f" if k else "#d62828" for k in ok])
        a.axhline(th, color="k", ls="--", lw=1.2)
        a.set_title(t, fontsize=10); a.set_xlabel("cặp ảnh #")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return True


def chart_history(hist, path):
    plt = _plt()
    if plt is None or not hist:
        return False
    r = [h["round"] for h in hist]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    series = [("sharp_gain", "Độ nét gain"), ("art_delta", "Artifact Δ"), ("style_ratio", "Style ratio"),
              ("wins", "Số chỉ số Plus thắng (/16)")]
    for a, (k, t) in zip(ax, series):
        v = [h.get(k) for h in hist]
        pts = [(x, y) for x, y in zip(r, v) if y is not None]
        if pts:
            a.plot(*zip(*pts), marker="o")
        a.set_title(t, fontsize=10); a.set_xlabel("round"); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return True


def chart_hist_color(out_orig, out_plus, style, path):
    """Histogram luma + phân bố 3 kênh: gốc vs Plus vs style (dùng cho manual test)."""
    plt = _plt()
    if plt is None:
        return False
    from imgops import luma
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    bins = np.linspace(0, 1, 65)
    for a, (t, f) in zip(ax, [("Luma", lambda x: luma(x)), ("R", lambda x: x[..., 0]),
                               ("G", lambda x: x[..., 1]), ("B", lambda x: x[..., 2])]):
        for lab, im, c in [("Model gốc", out_orig, "#e76f51"), ("Model Plus", out_plus, "#2a9d8f"), ("Style", style, "#555")]:
            h, _ = np.histogram(M._sub(f(im)), bins=bins, density=True)
            a.plot(bins[:-1], h, label=lab, color=c, lw=1.6, ls="--" if lab == "Style" else "-")
        a.set_title(t); a.grid(alpha=.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return True


# ---------------------------------------------------------------- HTML so sánh
_CSS = """body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:16px}
h1,h2{font-weight:600}a{color:#7cc4ff}.pair{border:1px solid #333;border-radius:10px;padding:12px;margin:18px 0;background:#181818}
.cmp{position:relative;overflow:auto;background:#000;max-height:80vh}.cmp .wrap{position:relative;display:inline-block;line-height:0}
.cmp img{display:block;max-width:100%}.fit img{max-width:100%}.full img{max-width:none}
.cmp .top{position:absolute;left:0;top:0;clip-path:inset(0 50% 0 0)}
.tag{position:absolute;top:8px;padding:2px 8px;background:#000a;border-radius:6px;font-size:13px;line-height:1.4}
table{border-collapse:collapse;font-size:13px;margin-top:8px}td,th{border:1px solid #333;padding:3px 8px;text-align:right}th:first-child,td:first-child{text-align:left}
.ctl{margin:8px 0;display:flex;gap:14px;align-items:center;flex-wrap:wrap}input[type=range]{flex:1;min-width:200px}
"""
_JS = """document.querySelectorAll('.pair').forEach(p=>{const r=p.querySelector('input[type=range]'),t=p.querySelector('.top'),c=p.querySelector('.cmp'),
b=p.querySelector('.zoom');const f=()=>{t.style.clipPath='inset(0 '+(100-r.value)+'% 0 0)'};r.addEventListener('input',f);f();
b.addEventListener('change',()=>{c.classList.toggle('full',b.checked);c.classList.toggle('fit',!b.checked)});});"""


def manual_index_html(items, title="Manual test: MicroAST gốc vs MicroAST-Plus"):
    """items: [{name, orig, plus, extra:[(label,file)], size:(w,h), info:str, metric_rows:[(name,o,p,icon)]}]"""
    parts = [f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title><style>{_CSS}</style>",
             f"<h1>{html.escape(title)}</h1><p>Kéo thanh trượt: bên trái = <b>model gốc</b>, bên phải = <b>MicroAST-Plus</b>. "
             f"Tích <i>Xem 1:1</i> để xem từng pixel ở độ phân giải gốc.</p>"]
    for it in items:
        n = html.escape(it["name"])
        w, h = it["size"]
        parts.append(f"<div class='pair'><h2>{n}</h2><div>{html.escape(it['info'])} — {w}×{h}px</div>"
                     f"<div class='ctl'><span>Gốc</span><input type='range' min='0' max='100' value='50'><span>Plus</span>"
                     f"<label><input class='zoom' type='checkbox'> Xem 1:1</label></div>"
                     f"<div class='cmp fit'><div class='wrap'><img src='{html.escape(it['plus'])}' alt='plus'>"
                     f"<img class='top' src='{html.escape(it['orig'])}' alt='orig'>"
                     f"<span class='tag' style='left:8px'>GỐC</span><span class='tag' style='right:8px'>PLUS</span></div></div>")
        links = " · ".join(f"<a href='{html.escape(f)}'>{html.escape(l)}</a>" for l, f in it.get("extra", []))
        parts.append(f"<p>{links}</p>")
        if it.get("metric_rows"):
            parts.append("<table><tr><th>Chỉ số</th><th>Gốc</th><th>Plus</th><th></th></tr>" + "".join(
                f"<tr><td>{html.escape(a)}</td><td>{o}</td><td>{p}</td><td>{ic}</td></tr>" for a, o, p, ic in it["metric_rows"]) + "</table>")
        parts.append("</div>")
    parts.append(f"<script>{_JS}</script>")
    return "\n".join(parts)
