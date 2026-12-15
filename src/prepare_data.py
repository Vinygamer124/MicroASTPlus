"""Tải & thu nhỏ dataset. Giữ 20 content + 20 style làm tập đánh giá cố định (không dùng để train)."""
import argparse, io, json, os, random, shutil, tarfile, zipfile, requests
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from tqdm import tqdm

def dl(url, dst):
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for ch in r.iter_content(1 << 20): f.write(ch)

def save(im, path, side):
    im = im.convert("RGB"); s = side / min(im.size)
    if s < 1: im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    im.save(path, quality=90)

def coco(n, out, tmp):
    os.makedirs(out, exist_ok=True)
    z = f"{tmp}/ann.zip"; dl("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", z)
    with zipfile.ZipFile(z) as zf: info = json.load(zf.open("annotations/instances_train2017.json"))
    names = sorted(i["file_name"] for i in info["images"]); random.Random(0).shuffle(names); names = names[:n]
    def one(nm):
        p = f"{out}/{nm}"
        if os.path.exists(p): return
        try:
            r = requests.get(f"http://images.cocodataset.org/train2017/{nm}", timeout=30); r.raise_for_status()
            save(Image.open(io.BytesIO(r.content)), p, 512)
        except Exception as e: print("skip", nm, e)
    with ThreadPoolExecutor(16) as ex: list(tqdm(ex.map(one, names), total=len(names), desc="coco"))

def div2k(out, tmp):
    os.makedirs(out, exist_ok=True)
    z = f"{tmp}/div2k.zip"; dl("http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip", z)
    with zipfile.ZipFile(z) as zf:
        for nm in tqdm([n for n in zf.namelist() if n.endswith(".png")], desc="div2k"):
            save(Image.open(zf.open(nm)), f"{out}/{os.path.basename(nm)[:-4]}.jpg", 768)

def wikiart(n, out):
    from datasets import load_dataset
    os.makedirs(out, exist_ok=True)
    ds = load_dataset("huggan/wikiart", split="train", streaming=True).shuffle(seed=0, buffer_size=2000)
    for i, ex in enumerate(tqdm(ds, total=n, desc="wikiart")):
        if i >= n: break
        save(ex["image"], f"{out}/{i:06d}.jpg", 512)

def dtd(out, tmp):
    os.makedirs(out, exist_ok=True)
    t = f"{tmp}/dtd.tar.gz"; dl("https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz", t)
    with tarfile.open(t) as tf:
        for m in tqdm([m for m in tf.getmembers() if m.name.endswith(".jpg")], desc="dtd"):
            save(Image.open(tf.extractfile(m)), f"{out}/{os.path.basename(m.name)}", 512)

def holdout(src, dst, k=20):
    os.makedirs(dst, exist_ok=True)
    fs = sorted(os.listdir(src))[:k]
    for f in fs: shutil.move(f"{src}/{f}", f"{dst}/{f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", type=int, default=20000); ap.add_argument("--wikiart", type=int, default=20000)
    ap.add_argument("--div2k", default="true"); ap.add_argument("--dtd", default="true")
    a = ap.parse_args(); tmp = "tmp"; os.makedirs(tmp, exist_ok=True)
    coco(a.coco, "data/coco", tmp); wikiart(a.wikiart, "data/wikiart")
    if a.div2k == "true": div2k("data/div2k", tmp)
    if a.dtd == "true": dtd("data/dtd", tmp)
    holdout("data/coco", "data/eval/content"); holdout("data/wikiart", "data/eval/style")
    shutil.rmtree(tmp, ignore_errors=True)
