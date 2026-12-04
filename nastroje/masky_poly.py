"""Vrstvy z přirozeného obrazu: ruční mnohoúhelník kolem krámu/postavy, GrabCut ho přichytí k hranám (uvnitř jistě objekt, vně jistě pozadí)."""
import sys, json, cv2, numpy as np
src, out = sys.argv[1], sys.argv[2]; G = json.load(open(sys.argv[3], encoding="utf-8"))
im = cv2.imread(src); H, W = im.shape[:2]; nah = im.copy(); meta = []; fl = cv2.bilateralFilter(im, 7, 40, 7)
for g in G:
    p = np.zeros((H, W), np.uint8); cv2.fillPoly(p, [np.array(g["poly"], np.int32)], 255)
    pas = g.get("pas", 13); k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pas + 1, 2 * pas + 1))
    mk = np.full((H, W), cv2.GC_BGD, np.uint8); mk[cv2.dilate(p, k) > 0] = cv2.GC_PR_BGD; mk[p > 0] = cv2.GC_PR_FGD; mk[cv2.erode(p, k) > 0] = cv2.GC_FGD
    ys, xs = np.where(mk != cv2.GC_BGD); x0, y0, x1, y1 = max(0, xs.min() - 8), max(0, ys.min() - 8), min(W, xs.max() + 9), min(H, ys.max() + 9)
    sub = mk[y0:y1, x0:x1].copy(); bg = np.zeros((1, 65)); fg = np.zeros((1, 65))
    cv2.grabCut(fl[y0:y1, x0:x1], sub, None, bg, fg, 5, cv2.GC_INIT_WITH_MASK)
    m = np.zeros((H, W), np.uint8); m[y0:y1, x0:x1] = np.where((sub == 1) | (sub == 3), 255, 0)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k7, iterations=2); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k7)
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); c = max(c, key=cv2.contourArea); m[:] = 0; cv2.drawContours(m, [c], -1, 255, -1)
    cv2.drawContours(nah, [c], -1, (90, 230, 255), 3)
    a = cv2.GaussianBlur(m, (0, 0), 1.2); ys, xs = np.where(a > 30); bx = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    cv2.imwrite(f"{out}/{g['id']}.webp", np.dstack([im, a])[bx[1]:bx[3], bx[0]:bx[2]], [cv2.IMWRITE_WEBP_QUALITY, 88])
    meta.append({"id": g["id"], "x": round(bx[0] / W * 100, 3), "y": round(bx[1] / H * 100, 3), "w": round((bx[2] - bx[0]) / W * 100, 3), "h": round((bx[3] - bx[1]) / H * 100, 3)})
cv2.imwrite(f"{out}/_nahled.jpg", cv2.resize(nah, (1152, 768)), [cv2.IMWRITE_JPEG_QUALITY, 84]); json.dump(meta, open(f"{out}/vrstvy.json", "w"))
