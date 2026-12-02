"""1.0-3-73: odvozená vrstva postavy — přebarvená / jinak ušitá varianta hotové vrstvy (FLUX Kontext jen změní látku).
Tvar zůstává na pixel stejný: alfa se bere z původní vrstvy, takže sedí i všechny masky (-skryva, -stin, __<oděv>-skryva…),
které se zkopírují pod novým jménem a zapíšou do skryva.json.
python3 nastroje/odvozena_vrstva.py <puvodni> <nova> <vysledek-kontext.png> <x0,y0,x1,y1>"""
import sys, json, shutil
import numpy as np
from PIL import Image
from pathlib import Path
P = Path(__file__).resolve().parent.parent / "img" / "postava"


def zpet_z_kontextu(out, w, h):
    """FluxKontextImageScale vstup ořízne na střed na svůj poměr stran a zvětší. Vrátí výsledek zmenšený zpět
    a posun (ox, oy) do původního výřezu w × h — bez natažení, takže obsah sedí na původní alfu."""
    W, H = out.size
    if W / H > w / h:                       # vstup byl oříznutý shora a zdola
        ch = w * H / W
        return out.resize((w, round(ch)), Image.LANCZOS), (0, round((h - ch) / 2))
    cw = h * W / H                          # oříznutý zleva a zprava
    return out.resize((round(cw), h), Image.LANCZOS), (round((w - cw) / 2), 0)


def udelej(src, dst, png, bb):
    puv = Image.open(P / f"{src}.webp").convert("RGBA")
    x0, y0, x1, y1 = bb
    plat = puv.copy()                                   # okraje mimo výřez Kontextu zůstanou z původní vrstvy
    k, (ox, oy) = zpet_z_kontextu(Image.open(png).convert("RGB"), x1 - x0, y1 - y0)
    plat.paste(k, (x0 + ox, y0 + oy))
    a = np.array(plat); a[..., 3] = np.array(puv)[..., 3]
    # okraj: kde Kontext nechal bílé pozadí uvnitř alfy (tenké lemy), vezmi barvu původní vrstvy ztmavenou k nové
    from scipy import ndimage
    vnitrek = ndimage.binary_erosion(a[..., 3] > 200, iterations=4)            # jen okrajový pás (bílé pozadí prosáklé do lemu)
    bila = (a[..., :3].min(2) > 232) & (a[..., 3] > 0) & ~vnitrek
    if not BILA_POVOLENA:                       # látka bez bílé (plášť, brokát): každá nová bílá skvrna je prosáklé pozadí
        po = np.array(puv)[..., :3]
        bila |= (a[..., :3].min(2) > 215) & (a[..., 3] > 0) & (po.min(2) < 200)
    if BILA_POVOLENA:
        a[bila, :3] = np.array(puv)[bila, :3]
    else:                                        # barva nové látky (medián) se stínováním podle původní vrstvy
        po = np.array(puv)[..., :3].astype(float)
        ok = (a[..., 3] > 200) & ~bila
        med = np.median(a[ok][:, :3], axis=0) if ok.any() else np.array([60, 60, 60])
        jas = po.mean(2, keepdims=True) / max(1.0, np.median(po[a[..., 3] > 200].mean(1)))
        a[bila, :3] = np.clip(med * jas[bila], 0, 255).astype("uint8")
    out = Image.fromarray(a)
    out.save(P / f"{dst}.webp", "WEBP", quality=92)
    out.resize((512, 768), Image.LANCZOS).save(P / f"{dst}-m.webp", "WEBP", quality=88)
    j = json.load(open(P / "skryva.json"))
    for f in P.glob(f"{src}*.webp"):
        rest = f.name[len(src):-5]
        if not rest or rest in ("-m", "-barva", "-barva-m") or not (rest.startswith("-") or rest.startswith("__")):
            continue
        if rest.startswith("-") and not any(rest.startswith(s) for s in ("-skryva", "-stin", "-helma", "-kape", "-vlasy")):
            continue          # jiná vrstva se stejným začátkem jména (např. brigantina-s-platovymi-rameny)
        shutil.copy(f, P / f"{dst}{rest}.webp")
    for sez in ("obleceni", "telo"):
        nove = {n.replace(src, dst, 1) for n in j[sez] if n == src or n.startswith(src + "__")}
        j[sez] = sorted(set(j[sez]) | nove)
    json.dump(j, open(P / "skryva.json", "w"), ensure_ascii=False)
    print(dst, "ok")


BILA_POVOLENA = True

if __name__ == "__main__":
    BILA_POVOLENA = "bez-bile" not in sys.argv
    udelej(sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(",")])
