"""Příručka poutníka (PDF) — generátor. 1.0-3-59.
Spuštění z kořene grafického repa:  python3 nastroje/prirucka_pdf.py [cíl.pdf]
Výchozí cíl: ../kralovske-stezky/Kralovske-stezky-manual.pdf. Potřebuje Playwright + Chromium (bez placených služeb).
Text kapitol je v KAPITOLY níže — při změně pravidel uprav a spusť znovu."""
import html, os, sys, pathlib

KOREN = pathlib.Path(__file__).resolve().parent.parent
IMG = KOREN / "img"
CIL = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else KOREN.parent / "kralovske-stezky" / "Kralovske-stezky-manual.pdf"
VERZE = "1.0"

HRA = KOREN.parent / "kralovske-stezky"
sys.path.insert(0, str(HRA))
import handbook                                            # noqa: E402 — obsah příručky je jeden pro hru i PDF
KAPITOLY = [(k["t"], k["uvod"], k["obr"], [(x["t"], x["d"], x["obr"]) for x in k["karty"]]) for k in handbook.PRIRUCKA]


FONTY = pathlib.Path("/home/claude/knihovny/node_modules/@fontsource")
CACHE = pathlib.Path("/tmp/prirucka-obr")


def obr(cesta, vel=520):
    """Obrázek převedený na kolorovanou rytinu na pergamenu (stejný styl jako ilustrace knih), uložený do cache."""
    import importlib.util
    CACHE.mkdir(exist_ok=True)
    cil = CACHE / (cesta.replace("/", "_") + f"-{vel}.jpg")
    if not cil.exists():
        if cesta.startswith("knihy/"):                   # ilustrace knih už styl mají
            from PIL import Image
            Image.open(IMG / (cesta + ".webp")).convert("RGB").resize((vel, vel)).save(cil, quality=86)
        else:
            spec = importlib.util.spec_from_file_location("ik", KOREN / "nastroje" / "ilustrace_knih.py")
            ik = importlib.util.module_from_spec(spec); spec.loader.exec_module(ik)
            ik.VEL = vel
            src = IMG / (cesta + ".webp")
            assert src.exists(), cesta
            ik.rytina(str(src), .5, __import__("zlib").crc32(cesta.encode()) % 97).convert("RGB").save(cil, quality=86)
    return cil.as_uri()


def papir():
    import importlib.util
    cil = CACHE / "pergamen.jpg"
    CACHE.mkdir(exist_ok=True)
    if not cil.exists():
        spec = importlib.util.spec_from_file_location("ik", KOREN / "nastroje" / "ilustrace_knih.py")
        ik = importlib.util.module_from_spec(spec); spec.loader.exec_module(ik)
        from PIL import Image
        ik.pergamen(1400, 7).resize((1240, 1754), Image.BICUBIC).save(cil, quality=84)
    return cil.as_uri()


def font_face():
    out = []
    for rodina, bal, varianty in (("KSGot", "grenze-gotisch", (("400", "normal"), ("700", "normal"))),
                                  ("KSSer", "eb-garamond", (("400", "normal"), ("400", "italic"), ("600", "normal"), ("700", "normal")))):
        for sub in ("latin", "latin-ext"):
            for w, st in varianty:
                f = FONTY / bal / "files" / f"{bal}-{sub}-{w}-{st}.woff2"
                out.append(f"@font-face{{font-family:'{rodina}{'X' if sub == 'latin-ext' else ''}';src:url('{f.as_uri()}');font-weight:{w};font-style:{st}}}")
    return "\n".join(out)


CSS = """
@page{size:A4;margin:0}
*{box-sizing:border-box}
body{margin:0;font-family:KSSer,KSSerX,Georgia,serif;color:#2e1d10}
.str{width:210mm;height:297mm;padding:20mm 19mm 16mm;page-break-after:always;position:relative;overflow:hidden;background-size:cover}
.str::before{content:"";position:absolute;inset:9mm;border:2px solid #7a4a20;outline:1px solid #a87a40;outline-offset:3px;pointer-events:none}
.got{font-family:KSGot,KSGotX,serif}
.titul{text-align:center;padding-top:36mm}
.titul h1{font-family:KSGot,KSGotX,serif;font-size:56pt;margin:0;color:#6b1a10;line-height:1}
.titul .pod{font-style:italic;font-size:20pt;margin:6mm 0 8mm;color:#4a2e16}
.titul img{width:118mm;height:118mm;border-radius:2px}
.titul .ver{letter-spacing:.3em;font-size:10pt;color:#7a4a20;margin-top:8mm}.titul .web{font-size:11pt;margin-top:3mm}
.pecet{position:absolute;right:26mm;top:22mm;width:24mm;height:24mm;border-radius:50%;background:radial-gradient(circle at 40% 35%,#c33,#7a1414);
  box-shadow:0 3px 8px #0006;display:flex;align-items:center;justify-content:center;font:700 15pt KSGot,KSGotX,serif;color:#f3d9a0}
h2{font-family:KSGot,KSGotX,serif;font-weight:700;font-size:36pt;margin:0 0 3mm;color:#6b1a10;line-height:1.05}
h2 small{display:block;font-family:KSSer,KSSerX,serif;font-size:10pt;letter-spacing:.3em;color:#8a5a2a;font-weight:400}
.hlava{display:flex;gap:7mm;align-items:flex-start;margin-bottom:5mm}
.hlava img{width:78mm;height:78mm;flex:none}
.uvod{font-size:15.5pt;line-height:1.45;margin:4mm 0 0}
.uvod::first-letter{font-family:KSGot,KSGotX,serif;float:left;font-size:52pt;line-height:.8;padding:4px 6px 0 0;color:#8a1a10}
.ozd{text-align:center;color:#8a5a2a;margin:1mm 0 4mm;letter-spacing:.5em}
.karty{display:grid;grid-template-columns:1fr;gap:5mm}
.k{display:flex;gap:5mm;align-items:center;break-inside:avoid}
.k img{width:30mm;height:30mm;flex:none}
.k b{display:block;font-family:KSGot,KSGotX,serif;font-weight:400;color:#6b1a10;font-size:19pt;line-height:1.05;margin-bottom:1.5mm}
.k p{margin:0;font-size:12.6pt;line-height:1.4}
.husto .karty{grid-template-columns:1fr 1fr;gap:6mm 6mm}.husto .k{align-items:flex-start}.husto .k img{width:26mm;height:26mm}
.husto .k p{font-size:11.6pt}.husto .k b{font-size:17pt}
.obsah ol{font-size:15pt;line-height:1.85;columns:1;margin-top:6mm}.obsah li::marker{font-family:KSGot,KSGotX,serif;color:#8a1a10}
.pozn{font-style:italic;font-size:11pt;color:#4a2e16;margin-top:8mm}
.konec{position:absolute;bottom:18mm;left:0;right:0;text-align:center;font:400 18pt KSGot,KSGotX,serif;color:#6b1a10}
.cislo{position:absolute;bottom:12mm;left:0;right:0;text-align:center;font-size:9pt;color:#7a4a20}
"""


def stranky():
    e = html.escape
    bg = f' style="background-image:url({papir()})"'
    out = [f"""<section class="str titul"{bg}><h1>Královské stezky</h1><div class="pod">Příručka poutníka</div>
      <img src="{obr('mesto-brana', 900)}"><div class="ver">VERZE {VERZE} · KUTNOHORSKO, LÉTA PÁNĚ 1403</div>
      <div class="web">hra.libricivitatis.eu</div></section>"""]
    out.append(f'<section class="str obsah"{bg}><h2>Obsah</h2><div class="ozd">✦ ✦ ✦</div><ol>' + "".join(f"<li>{e(k[0])}</li>" for k in KAPITOLY) +
               '</ol><p class="pozn">Hra se hraje v prohlížeči na počítači i v mobilu. Všechna pravidla do posledního čísla najdeš ve hře: '
               'Ostatní → Příručka → Podrobná pravidla.</p></section>')
    for i, (nz, uv, hero, karty) in enumerate(KAPITOLY, 1):
        kk = "".join(f'<div class="k"><img src="{obr(o, 360)}"><div><b>{e(t)}</b><p>{e(p)}</p></div></div>' for t, p, o in karty)
        konec = '<div class="konec">Ať ti stezky přejí, poutníku.</div>' if i == len(KAPITOLY) else f'<div class="cislo">— {i + 2} —</div>'
        out.append(f'<section class="str{" husto" if len(karty) > 5 else ""}"{bg}><div class="hlava"><div><h2><small>KAPITOLA {i}</small>{e(nz)}</h2>'
                   f'<p class="uvod">{e(uv)}</p></div><img src="{obr(hero, 640)}"></div><div class="ozd">✦ ✦ ✦</div>'
                   f'<div class="karty">{kk}</div>{konec}</section>')
    return f"<!DOCTYPE html><html lang=cs><meta charset=utf-8><style>{font_face()}{CSS}</style><body>{''.join(out)}</body></html>"


def slug(cesta):
    return cesta.replace("/", "-")


def web_obrazky():
    """Rytiny pro příručku ve hře → img/prirucka/<slug>.webp (+ -m)."""
    import importlib.util
    from PIL import Image
    spec = importlib.util.spec_from_file_location("ik", KOREN / "nastroje" / "ilustrace_knih.py")
    ik = importlib.util.module_from_spec(spec); spec.loader.exec_module(ik)
    cil = IMG / "prirucka"; cil.mkdir(exist_ok=True)
    cesty = {k[2] for k in KAPITOLY} | {o for k in KAPITOLY for _, _, o in k[3]}
    for c in sorted(cesty):
        if c.startswith("knihy/"):
            im = Image.open(IMG / (c + ".webp")).convert("RGB")
        else:
            ik.VEL = 640
            im = ik.rytina(str(IMG / (c + ".webp")), .5, __import__("zlib").crc32(c.encode()) % 97).convert("RGB")
        im.resize((640, 640), Image.LANCZOS).save(cil / (slug(c) + ".webp"), quality=80, method=6)
        im.resize((300, 300), Image.LANCZOS).save(cil / (slug(c) + "-m.webp"), quality=80, method=6)
    print(len(cesty), "obrázků →", cil)


def main():
    web_obrazky()
    from playwright.sync_api import sync_playwright
    tmp = pathlib.Path("/tmp/prirucka.html")
    tmp.write_text(stranky(), encoding="utf-8")
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox", "--allow-file-access-from-files"])
        pg = b.new_page()
        pg.goto(tmp.as_uri(), wait_until="load")
        pg.evaluate("document.fonts.ready")
        pg.pdf(path=str(CIL), format="A4", print_background=True, prefer_css_page_size=True)
        b.close()
    tmp.unlink()
    print("PDF →", CIL, os.path.getsize(CIL) // 1024, "kB")


if __name__ == "__main__":
    main()
