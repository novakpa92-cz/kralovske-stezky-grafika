"""1.0-3-73 (Pavel 2. 12.): nová poloha dlaně ke kuši — ruka položená na konci pažby.
Postup: (1) Kontext položí ruku na pažbu, (2) druhý Kontext kuši odstraní (ruka zůstane) → ruku jde čistě vyříznout z bílého pozadí.
Výsledek = vrstva ruka-pest-prava-<sx>-opora (od zápěstí dolů, překryje původní otevřenou dlaň těla).
python3 nastroje/dlan_opora.py <sx> <vstup-800x1000.png> <kontext-ruka.png> <kontext-bez-kuse.png>"""
import sys
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from odvozena_vrstva import zpet_z_kontextu
P = Path(__file__).resolve().parent.parent / "img" / "postava"
X0, Y0 = 60, 560          # výřez kv-opora: (60,560)–(460,1060), zvětšený na 800 × 1000


def vrat(png, w, h, podklad):
    img = png if isinstance(png, Image.Image) else Image.open(png).convert("RGB")
    k, (ox, oy) = zpet_z_kontextu(img, w, h)
    out = podklad.copy(); out.paste(k, (ox, oy)); return out


def udelej(sx, vstup, ruka, bez):
    vin = Image.open(vstup).convert("RGB")
    r1 = vrat(ruka, 800, 1000, vin)
    r1s = Image.open(ruka).convert("RGB")
    r2 = vrat(vrat(bez, *r1s.size, r1s), 800, 1000, vin)          # bez kuše: nejdřív do rozměru výsledku 1, pak zpět
    a = np.asarray(r2).astype(int)
    tel = np.asarray(Image.open(P / f"postava-telo-{sx}.webp").convert("RGBA"))[..., 3]
    od = np.asarray(Image.open(P / (("odev-muz-lnena-kosile" if sx == "muz" else "odev-zena-lnena-kosilka") + ".webp")).convert("RGBA"))[..., 3]
    pb = Image.open(P / f"ruka-pest-prava-{sx}.webp").getbbox()
    vyr = lambda m: np.asarray(Image.fromarray(m[Y0:Y0 + 500, X0:X0 + 400]).resize((800, 1000))) > 60
    tel_c, od_c = vyr(tel), vyr(od)
    box = np.zeros(a.shape[:2], bool)
    box[(pb[1] - 25 - Y0) * 2:(pb[3] + 60 - Y0) * 2, max(0, (pb[0] - 45 - X0) * 2):(pb[2] + 45 - X0) * 2] = True
    zona = np.zeros_like(box)                                       # kde byla původní dlaň těla
    zona[(pb[1] - 10 - Y0) * 2:(pb[3] + 30 - Y0) * 2, max(0, (pb[0] - 25 - X0) * 2):(pb[2] + 25 - X0) * 2] = True
    neb = ~((a.min(2) > 226) & ((a.max(2) - a.min(2)) < 18))
    m = neb & box & ~od_c & ~(tel_c & ~zona)
    m = ndimage.binary_opening(m, iterations=2)
    lab, n = ndimage.label(m)
    if n > 1:
        vel = ndimage.sum(m, lab, range(1, n + 1)); m = lab == (1 + int(np.argmax(vel)))
    m = ndimage.binary_erosion(ndimage.binary_fill_holes(m), iterations=2)     # bez bílého lemu
    al = np.asarray(Image.fromarray((m * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(1.0)))
    vrs = Image.fromarray(np.dstack([a.astype("uint8"), al])).resize((400, 500), Image.LANCZOS)
    c = Image.new("RGBA", (1024, 1536)); c.alpha_composite(vrs, (X0, Y0))
    # původní otevřená dlaň těla v zóně, kterou nová ruka nepřekryje, se schová maskou „ruka-dlan“ — tady stačí překryv
    c.save(P / f"ruka-pest-prava-{sx}-opora.webp", "WEBP", quality=92)
    c.resize((512, 768), Image.LANCZOS).save(P / f"ruka-pest-prava-{sx}-opora-m.webp", "WEBP", quality=88)
    print(sx, "ok", c.getbbox())


if __name__ == "__main__":
    udelej(*sys.argv[1:5])
