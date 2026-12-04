"""Masky klikacích skupin z jedné malby (GrabCut): skupina = seznam objektů {box, pts(jistě objekt), neg(jistě pozadí)} nebo poly. -> vrstvy RGBA, vrstvy.json, náhled."""
import sys, json, cv2, numpy as np
src, out = sys.argv[1], sys.argv[2]; G = json.load(open(sys.argv[3], encoding="utf-8"))
im = cv2.imread(src); H, W = im.shape[:2]; nah = im.copy(); meta = []
lab_im = cv2.bilateralFilter(im, 7, 40, 7)
for g in G:
    m = np.zeros((H, W), np.uint8)
    if "poly" in g: cv2.fillPoly(m, [np.array(g["poly"], np.int32)], 255)
    for o in g.get("obj", []):
        x0, y0, x1, y1 = o["box"]; p = 30
        X0, Y0, X1, Y1 = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
        sub = lab_im[Y0:Y1, X0:X1]; mk = np.full(sub.shape[:2], cv2.GC_BGD, np.uint8)
        mk[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = cv2.GC_PR_BGD
        cx, cy, rx, ry = (x0 + x1) // 2 - X0, (y0 + y1) // 2 - Y0, int((x1 - x0) * .36), int((y1 - y0) * .42)
        cv2.ellipse(mk, (cx, cy), (rx, ry), 0, 0, 360, cv2.GC_PR_FGD, -1)
        for q in o.get("pts", []): cv2.circle(mk, (q[0] - X0, q[1] - Y0), o.get("r", 16), cv2.GC_FGD, -1)
        for q in o.get("neg", []): cv2.circle(mk, (q[0] - X0, q[1] - Y0), 14, cv2.GC_BGD, -1)
        bg = np.zeros((1, 65), np.float64); fg = np.zeros((1, 65), np.float64)
        cv2.grabCut(sub, mk, None, bg, fg, 8, cv2.GC_INIT_WITH_MASK)
        mm = np.where((mk == 1) | (mk == 3), 255, 0).astype(np.uint8)
        m[Y0:Y1, X0:X1] = np.maximum(m[Y0:Y1, X0:X1], mm)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); mx = max(st[1:, 4]) if n > 1 else 0
    for i in range(1, n):
        if st[i, 4] < mx * 0.05: m[lab == i] = 0
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); m[:] = 0; cv2.drawContours(m, cnt, -1, 255, -1)
    m = cv2.GaussianBlur(m, (0, 0), 2.2); m = np.where(m > 127, 255, 0).astype(np.uint8); m = cv2.GaussianBlur(m, (0, 0), 1.1)   # vyhlazený okraj
    ys, xs = np.where(m > 40); bx = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    cv2.imwrite(f"{out}/{g['id']}.webp", np.dstack([im, m])[bx[1]:bx[3], bx[0]:bx[2]], [cv2.IMWRITE_WEBP_QUALITY, 90])
    c, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(nah, c, -1, (120, 230, 255), 4)
    meta.append({"id": g["id"], "n": g["n"], "x": round(bx[0] / W * 100, 3), "y": round(bx[1] / H * 100, 3), "w": round((bx[2] - bx[0]) / W * 100, 3), "h": round((bx[3] - bx[1]) / H * 100, 3)})
cv2.imwrite(f"{out}/_nahled.jpg", cv2.resize(nah, (1152, 768)), [cv2.IMWRITE_JPEG_QUALITY, 82])
json.dump(meta, open(f"{out}/vrstvy.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(json.dumps(meta, ensure_ascii=False))
