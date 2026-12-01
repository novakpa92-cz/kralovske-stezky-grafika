"""1.0-3-59: ilustrace knih z existujících scén — kolorovaná sepie, pergamenový okraj s rámečkem.
Spuštění: python3 nastroje/ilustrace_knih.py  (z kořene grafického repa). Bez ComfyUI, jen Pillow."""
import os, random
from PIL import Image, ImageFilter, ImageOps, ImageChops, ImageDraw, ImageEnhance

KOREN = os.path.join(os.path.dirname(__file__), "..", "img")
CIL = os.path.join(KOREN, "knihy", "ilustrace-nove")
VEL = 900

# cílový název → (zdroj, posun výřezu 0..1 vodorovně)
ZDROJE = {
    # příručky a mistrovské knihy (dovednosti bez vlastní staré ilustrace)
    "dov-mining": ("mesto-dul", .5), "dov-woodcut": ("pribehy/pribeh-milir", .45), "dov-farming": ("mesto-mlyn", .4),
    "dov-smithing": ("mesto-kovar", .5), "dov-herbal": ("mesto-apatykar", .35), "dov-trading": ("mesto-trziste", .5),
    "dov-firstaid": ("mesto-lazebnik", .4), "dov-tracking": ("situace/sit-lov-stopy", .4), "dov-riding": ("situace/sit-obchodnik", .6),
    "dov-persuasion": ("mesto-radnice", .5), "dov-gambling": ("mesto-hostinec", .55),
    # příběhy — ilustrace ke stránkám
    "zvon-1": ("situace/sit-zvony", .5), "zvon-2": ("mesto-dul", .3), "zvon-3": ("situace/sit-bludiste", .5), "zvon-4": ("mesto-chram", .5),
    "lapka-1": ("mesto-hostinec", .45), "lapka-2": ("pribehy/pribeh-mlyn", .5), "lapka-3": ("situace/sit-rybareni", .55), "lapka-4": ("situace/sit-prepadeni", .5),
    "poustevnik-1": ("bytosti/lov-vlk", .5), "poustevnik-2": ("situace/sit-zimni-cesta", .5), "poustevnik-3": ("pribehy/pribeh-tabor", .45), "poustevnik-4": ("situace/sit-hadanka", .62),
    "prsten-1": ("situace/sit-vahy", .45), "prsten-2": ("mesto-kovar", .5), "prsten-3": ("mesto-vetesnik", .55), "prsten-4": ("mesto-mincovna", .45),
    # starší písemnosti bez ilustrace
    "pis-pameti-mincmistra": ("mesto-mincovna", .3), "pis-legenda-barbora": ("mesto-chram", .3), "pis-pocasi-hvezdy": ("situace/sit-noc", .55),
    "pis-dopis-od-matky": ("pribehy/pribeh-ves", .5), "pis-kupecka-smlouva": ("mesto-banka", .5), "pis-zatykac": ("mesto-paserak", .4),
    "pis-kazani": ("pribehy/pribeh-kostelik", .5), "pis-paseracka-mapa": ("pribehy/pribeh-ostruvek", .5), "pis-posledni-vule": ("pribehy/pribeh-vez", .5),
    "pis-sifrovany-dopis": ("situace/sit-sifra", .3), "pis-cechovni-schuze": ("mesto-radnice", .65),
    "pis-poutnik-1": ("situace/sit-navrat", .5), "pis-poutnik-2": ("situace/sit-hadanka", .4), "pis-poutnik-3": ("situace/sit-vitezstvi", .5),
}

PERGAMEN = (233, 214, 170)
INKOUST = (92, 58, 30)


def pergamen(vel, seed):
    rnd = random.Random(seed)
    sum_ = Image.effect_noise((vel // 8, vel // 8), 22).resize((vel, vel), Image.BICUBIC).filter(ImageFilter.GaussianBlur(10))
    sm = ImageOps.autocontrast(sum_).point(lambda v: int(150 + v * .42))
    p = ImageOps.colorize(sm, (200, 160, 100), (250, 236, 200))
    # ztmavlé okraje papíru
    mask = Image.new("L", (vel, vel), 0); d = ImageDraw.Draw(mask)
    d.rectangle([vel * .06, vel * .06, vel * .94, vel * .94], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(vel * .06))
    tmavy = ImageChops.multiply(p, Image.new("RGB", (vel, vel), (214, 172, 118)))
    return Image.composite(p, tmavy, mask)


def rytina(src, posun, seed):
    raw = Image.open(src)
    alfa = raw.convert("RGBA").split()[3] if raw.mode in ("RGBA", "LA", "P") else None
    im = raw.convert("RGB")
    w, h = im.size; s = min(w, h)
    x = int((w - s) * posun); y = (h - s) // 2
    box = (x, y, x + s, y + s)
    im = im.crop(box).resize((VEL, VEL), Image.LANCZOS)
    papir = pergamen(VEL, seed)
    if alfa is not None and alfa.getextrema()[0] < 250:        # výřez s průhledností → rovnou na papír
        a = alfa.crop(box).resize((VEL, VEL), Image.LANCZOS)
        im = Image.composite(im, papir, a)
    # světlá kolorovaná rytina: stíny zvednuté, barvy jen naznačené
    seda = ImageOps.grayscale(im)
    tony = ImageOps.autocontrast(seda, cutoff=2).point(lambda v: int(70 + v * .74))
    sepie = ImageOps.colorize(tony, (88, 56, 28), (250, 236, 200))
    barva = ImageEnhance.Brightness(ImageEnhance.Color(im).enhance(.7)).enhance(1.25)
    obr = Image.blend(sepie, barva, .3).filter(ImageFilter.MedianFilter(3))
    obr = obr.filter(ImageFilter.UnsharpMask(2, 90, 3))     # 1.0-3-59: obrysy inkoustem vypadaly jako skvrny — jen doostření
    obr = ImageChops.multiply(obr, ImageEnhance.Brightness(papir).enhance(1.18))
    mask = Image.new("L", (VEL, VEL), 0); d = ImageDraw.Draw(mask)
    m = VEL * .085
    d.rectangle([m, m, VEL - m, VEL - m], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(VEL * .025))
    out = Image.composite(obr, papir, mask)
    # dvojitý rámeček a rohové ozdoby
    d = ImageDraw.Draw(out)
    a, b = VEL * .055, VEL * .072
    d.rectangle([a, a, VEL - a, VEL - a], outline=(120, 70, 32), width=4)
    d.rectangle([b, b, VEL - b, VEL - b], outline=(150, 96, 44), width=2)
    for cx in (a, VEL - a):
        for cy in (a, VEL - a):
            r = VEL * .022
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(150, 40, 30), outline=(110, 62, 28), width=3)
            r2 = r * .45
            d.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], fill=(214, 170, 70))
    return out


def main():
    os.makedirs(CIL, exist_ok=True)
    for i, (jm, (zdroj, posun)) in enumerate(sorted(ZDROJE.items())):
        out = rytina(os.path.join(KOREN, zdroj + ".webp"), posun, i)
        out.save(os.path.join(CIL, jm + ".webp"), quality=82, method=6)
        out.resize((480, 480), Image.LANCZOS).save(os.path.join(CIL, jm + "-m.webp"), quality=80, method=6)
    print(len(ZDROJE), "ilustrací →", CIL)


if __name__ == "__main__":
    main()
