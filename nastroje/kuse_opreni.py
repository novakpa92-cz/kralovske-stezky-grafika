"""1.0-3-73 (Pavel 2. 12.): kuše v ruce opřená o zem — překreslená svisle (FLUX Kontext, světlo shora), třmen na zemi u nohy,
na konci pažby leží dlaň (vrstva ruka-pest-prava-<sx>-opora). python3 nastroje/kuse_opreni.py <slug> <kontext.png>"""
import sys
import numpy as np
from PIL import Image
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ikona_bez_stinu import vyrez
R = Path(__file__).resolve().parent.parent / "img"
OSA_X, VRCH, ZEM, NAKLON = 244, 832, 1452, 13        # osa jako u meče (kde visí ruka), vršek pažby pod dlaní, zem


def udelej(slug, png):
    im = vyrez(png, sat=20, jas=150)
    a0 = np.array(im)                                                   # bílé okno mezi tětivou a lučištěm (uzavřené) taky pryč
    dira = (a0[..., :3].min(2) > 228) & ((a0[..., :3].max(2) - a0[..., :3].min(2)) < 14)
    from scipy import ndimage
    lab, n = ndimage.label(dira)
    if n:
        vel = ndimage.sum(dira, lab, range(1, n + 1))
        a0[np.isin(lab, [i + 1 for i, v in enumerate(vel) if v > 400]), 3] = 0
    im = Image.fromarray(a0).crop(Image.fromarray(a0).getbbox())
    im = im.rotate(NAKLON, expand=True, resample=Image.BICUBIC)        # spodek k noze (opírá se šikmo k tělu)
    im = im.crop(im.getbbox())
    s = (ZEM - VRCH) / im.height
    im = im.resize((round(im.width * s), ZEM - VRCH), Image.LANCZOS)
    a = np.asarray(im)[:, :, 3] > 60
    xs = np.where(a[: max(8, int(a.shape[0] * 0.05))].any(0))[0]       # vršek pažby
    cx = (xs[0] + xs[-1]) / 2
    for sx in ("muz", "zena"):
        c = Image.new("RGBA", (1024, 1536))
        c.alpha_composite(im, (round(OSA_X - cx), VRCH))
        c.save(R / "postava" / f"zbran-ruka-{slug}-{sx}.webp", "WEBP", quality=90)
        c.resize((512, 768), Image.LANCZOS).save(R / "postava" / f"zbran-ruka-{slug}-{sx}-m.webp", "WEBP", quality=88)
    print(slug, "ok", im.size)


if __name__ == "__main__":
    udelej(sys.argv[1], sys.argv[2])
