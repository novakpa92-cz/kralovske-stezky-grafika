"""1.0-3-73: ikona z ComfyUI (bílé pozadí) i se šedým stínem pod předmětem → průhledná 160 px.
Pozadí = zaplavení od okrajů přes neutrální světlé pixely (bílá i šedý stín). python3 nastroje/ikona_bez_stinu.py <png> <slug> [sat=22] [jas=135]"""
import sys
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "img" / "predmety" / "ikony"


def vyrez(src, sat=22, jas=135):
    a = np.asarray(Image.open(src).convert("RGB")).astype(int)
    neut = ((a.max(2) - a.min(2)) < sat) & (a.mean(2) > jas)
    lab, _ = ndimage.label(neut)
    okraj = set(lab[0]) | set(lab[-1]) | set(lab[:, 0]) | set(lab[:, -1]); okraj.discard(0)
    mask = ~np.isin(lab, list(okraj))
    lab2, n2 = ndimage.label(mask)
    if n2 > 1:
        vel = ndimage.sum(mask, lab2, range(1, n2 + 1))
        mask = np.isin(lab2, [i + 1 for i, v in enumerate(vel) if v > vel.max() * 0.05])
    mask = ndimage.binary_fill_holes(ndimage.binary_opening(mask, iterations=2))
    mask = ndimage.binary_erosion(mask, iterations=2)
    al = np.asarray(Image.fromarray((mask * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(1.0))).astype(float)
    al = np.clip((al - 50) * 1.4, 0, 255).astype("uint8")
    im = Image.fromarray(a.astype("uint8")); im.putalpha(Image.fromarray(al))
    return im.crop(Image.fromarray(al).getbbox())


if __name__ == "__main__":
    src, slug = sys.argv[1:3]
    o = dict(x.split("=") for x in sys.argv[3:])
    ik = vyrez(src, int(o.get("sat", 22)), int(o.get("jas", 135)))
    S = int(max(ik.size) * 1.08)
    c = Image.new("RGBA", (S, S)); c.alpha_composite(ik, ((S - ik.size[0]) // 2, (S - ik.size[1]) // 2))
    c.resize((160, 160), Image.LANCZOS).save(R / f"{slug}.webp", "WEBP", quality=88)
    print(slug, "ok")
