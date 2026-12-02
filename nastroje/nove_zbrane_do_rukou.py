"""1.0-3-73: nové zbraně a štíty do rukou postavy podle stejných pravidel jako zbrane_do_rukou.py (Pavel 27. 11.),
ale bez zdrojových pěstí — bere hotové pěsti a jejich polohy z img/postava/ruce.json.
  jednoruční čepelí šikmo nahoru přes tělo (51°, se štítem 61°), dýky 60°, pěst hned pod záštitou
  ratišťové / obouruční svisle patou na zemi, luky v levé za střed, štíty u pasu nakloněné horní hranou k tělu
  kuše (1.0-3-73, Pavel 2. 12.): opřená o zem — třmen dole, pažba nahoře v ruce
python3 nastroje/nove_zbrane_do_rukou.py [slug…]"""
import sys, json, math
import numpy as np
from PIL import Image
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "img"
POS, ZBR = R / "postava", R / "predmety" / "zbrane"
PX_SX = {"muz": 1340 / 178, "zena": 1337 / 166}
ZEM = 1450
INFO = json.load(open(POS / "ruce.json"))
NAKLON_JEDNORUCNI, NAKLON_DYKA, NAKLON_SE_STITEM, NAKLON_HLAVICE = 51, 60, 61, 67
ZBRANE = {   # slug: (druh, cm)
    "kutnohorsky-mec": ("visi", 95), "lapkovsky-rondel": ("dyka", 45), "okovany-cep": ("stoji", 150),
    "lovciho-tisovy-luk": ("luk", 185),
}
STITY = {"stit-s-kutnohorskym-erbem": 70}
STIT_POLOHA = (-65, -32, 30, 1.0)


def uloz(img, name):
    img.save(POS / f"{name}.webp", "WEBP", quality=90)
    img.resize((512, 768), Image.LANCZOS).save(POS / f"{name}-m.webp", "WEBP", quality=88)


def obsah(name):
    im = Image.open(ZBR / f"{name}.webp").convert("RGBA")
    return im.crop(im.getbbox())


def stred_x(im, fy):
    a = np.array(im)[..., 3]; y = int(fy * (im.size[1] - 1)); x = np.where(a[y] > 80)[0]
    if not len(x): return .5
    c = np.where(np.diff(x) > 1)[0]; seg = list(zip(np.r_[x[0], x[c + 1]], np.r_[x[c], x[-1]]))
    s = max(seg, key=lambda u: u[1] - u[0]); return (s[0] + s[1]) / 2 / im.size[0]


def jilec_u_zastity(im, H, p):
    a = np.array(im)[..., 3] > 80; Hi = a.shape[0]; w = a.sum(1)
    lo = int(Hi * .55); gy = lo + int(np.argmax(w[lo:int(Hi * .93)]))
    if w[gy] > np.median(w[lo:]) * 2.2:
        return min(.97, (gy + 2) / Hi + ((p["bot"] - p["top"]) / 2 - 6) / H)
    return .85


def poloz(im, H, grip, cil, rot):
    s = H / im.size[1]; im = im.resize((max(1, int(im.size[0] * s)), int(H)), Image.LANCZOS)
    gx, gy = grip[0] * im.size[0], grip[1] * im.size[1]
    pad = int(np.hypot(*im.size)) + 4
    big = Image.new("RGBA", (pad * 2, pad * 2)); big.alpha_composite(im, (int(pad - gx), int(pad - gy)))
    big = big.rotate(rot, resample=Image.BICUBIC, center=(pad, pad))
    out = Image.new("RGBA", (1024, 1536)); out.paste(big, (int(round(cil[0] - pad)), int(round(cil[1] - pad))), big)
    return out


def otoc_bod(x, y, c, ang):
    a = math.radians(ang); dx, dy = x - c[0], y - c[1]
    return c[0] + dx * math.cos(a) + dy * math.sin(a), c[1] - dx * math.sin(a) + dy * math.cos(a)


def v_pesti(im, H, grip, sx, ang):
    p = INFO[f"prava-{sx}"]; kl = (p["x"], p["top"] + 10)
    return poloz(im, H, grip, otoc_bod(p["x"], p["y"], kl, ang), ang)


def udelej(z, druh, cm):
    for sx in ("muz", "zena"):
        PX = PX_SX[sx]; H = cm * PX; im = obsah(f"zbran-{z}")
        P, Lv = INFO[f"prava-{sx}"], INFO[f"leva-{sx}"]
        if druh in ("visi", "dyka"):
            gy = jilec_u_zastity(im, H, P); gx = stred_x(im, gy)
            uloz(v_pesti(im, H, (gx, gy), sx, -(NAKLON_DYKA if druh == "dyka" else NAKLON_JEDNORUCNI)), f"zbran-ruka-{z}-{sx}")
            if druh == "visi":
                uloz(v_pesti(im, H, (gx, gy), sx, -NAKLON_SE_STITEM), f"zbran-ruka-{z}-{sx}-stit")
        elif druh == "stoji":
            gy = max(.3, (H - (ZEM - P["y"])) / H)
            uloz(poloz(im, H, (stred_x(im, gy), gy), (P["x"], P["y"]), 0), f"zbran-ruka-{z}-{sx}")
        elif druh == "luk":
            uloz(poloz(im, H, (stred_x(im, .5), .5), (Lv["x"], Lv["y"]), 0), f"zbran-ruka-{z}-{sx}")
    print(z, "ok")


def stit(s_, cm):
    for sx in ("muz", "zena"):
        dx, dy, rot, k = STIT_POLOHA; Lv = INFO[f"leva-{sx}"]
        uloz(poloz(obsah(s_), cm * PX_SX[sx] * k, (.5, .45), (Lv["x"] + dx, Lv["y"] + dy), rot), f"stit-ruka-{s_[5:]}-{sx}")
    print(s_, "ok")


if __name__ == "__main__":
    chci = set(sys.argv[1:])
    for z, (d, cm) in ZBRANE.items():
        if not chci or z in chci:
            if (ZBR / f"zbran-{z}.webp").exists():
                udelej(z, d, cm)
    for s_, cm in STITY.items():
        if (not chci or s_ in chci) and (ZBR / f"{s_}.webp").exists():
            stit(s_, cm)
