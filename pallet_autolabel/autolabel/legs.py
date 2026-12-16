"""Luật riêng cho pallet nhựa: màu pallet, dò chân, mặt trước / mặt hông, mép pallet, chấm điểm hình học.
Tắt bằng profile "legs": false khi dùng cho vật thể khác."""
import cv2
import numpy as np

from .geometry import _legs_of, _runs


def learn_pallet_color(items):
    """Học khoảng màu HSV của pallet từ vùng 7x7 quanh keypoint ảnh mẫu (keypoint nằm trên chân pallet).
    Khoảng hue nới ±8: chân pallet dưới đèn sáng ngả hue 110-111 (±4 cũ bỏ sót cả chân -> box cụt).
    Giữ ngưỡng S cũ: hạ S thì mặt trên có lỗ (xám nhạt) bị tính là pallet -> mép trên box bị đẩy lên.
    Thùng hàng (hue ~119) và sàn (hue 60-67) vẫn bị loại.
    items: list[(img_rgb, list keypoint của từng box)]."""
    H, S, V = [], [], []
    for img, kps_list in items:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        for kp in kps_list:
            for x, y, *_ in kp or []:
                x, y = int(round(x)), int(round(y))
                patch = hsv[max(0, y - 3):y + 4, max(0, x - 3):x + 4].reshape(-1, 3)
                H += patch[:, 0].tolist(); S += patch[:, 1].tolist(); V += patch[:, 2].tolist()
    if len(H) < 20:
        return None
    H, S, V = map(np.array, (H, S, V))
    return dict(h_lo=np.percentile(H, 5) - 8, h_hi=np.percentile(H, 95) + 8,
                s_min=max(25.0, 0.6 * np.percentile(S, 5)), v_min=max(20.0, 0.5 * np.percentile(V, 5)))


def pallet_mask(img_rgb, cm):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 0] >= cm["h_lo"]) & (hsv[..., 0] <= cm["h_hi"])
         & (hsv[..., 1] >= cm["s_min"]) & (hsv[..., 2] >= cm["v_min"])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(np.float32)


def edge_spill(img_rgb, box, cm):
    """Tỉ lệ màu pallet (ngưỡng S nới) ngay ngoài mép trái/phải box, ở dải chân. Cao = box cắt cụt pallet."""
    if not cm:
        return 0.0
    H, W = img_rgb.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    h = y2 - y1
    r0, r1 = max(0, int(y1 + 0.55 * h)), min(H, int(y1 + 0.8 * h))
    if r1 - r0 < 2:
        return 0.0
    loose = dict(cm, s_min=max(20.0, 0.4 * cm["s_min"]))
    out = []
    for a, b in ((x1 - 25, x1 - 3), (x2 + 3, x2 + 25)):
        a, b = max(0, a), min(W, b)
        if b - a >= 5:
            out.append(pallet_mask(img_rgb[r0:r1, a:b], loose).mean())
    return float(max(out)) if out else 0.0


def fit_legs(img_rgb, box, tmpl, cm, max_change=0.35, off=(0, 0, 0, 0)):
    """Dò chân pallet thật theo màu.
    - Cột: tìm các dải màu pallet ở vùng dưới mặt pallet -> mỗi dải là 1 chân; keypoint đặt ở tâm chân.
    - Hàng: MỖI CHÂN tự đo mép trên/dưới của nó -> điểm theo đúng độ nghiêng phối cảnh
      (pallet nhìn chéo: chân gần camera thấp hơn chân xa).
    - Box: mép ngoài 2 chân biên, mép trên cao nhất / dưới thấp nhất của các chân, + bù lệch học từ ảnh mẫu.
    Trả về (box, keypoints, q) với q = chỉ số hình học để chấm tự tin, hoặc None nếu không dò được."""
    legs = _legs_of(tmpl) if cm else None
    if not legs:
        return None
    t = np.asarray(tmpl, float)
    Himg, Wimg = img_rgb.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    # nới 20% ngang: box detector có khi cắt cụt 1 đầu pallet
    X1, X2 = int(max(0, x1 - 0.2 * w)), int(min(Wimg, x2 + 0.2 * w))
    Y1, Y2 = int(max(0, y1 - 0.3 * h)), int(min(Himg, y2 + 0.3 * h))
    if X2 - X1 < 10 or Y2 - Y1 < 6:
        return None
    m = pallet_mask(img_rgb[Y1:Y2, X1:X2], cm)

    # cột: dải dưới mặt pallet (lỗ tối xen giữa các chân)
    vt, vb = t[[i for i, _ in legs], 1].mean(), t[[j for _, j in legs], 1].mean()
    r0, r1 = int(y1 + (vt + 0.4 * (vb - vt)) * h) - Y1, int(y1 + vb * h) - Y1
    r0, r1 = max(0, r0), min(m.shape[0], r1)
    if r1 - r0 < 3:
        return None
    col = np.convolve(m[r0:r1].mean(0), np.ones(5) / 5, mode="same")
    # 0.7: ngưỡng 0.5 dính cả mặt hông trong của chân (phối cảnh) -> tâm chân lệch
    runs = [r for r in _runs(col > 0.7, 0.04 * w) if r[1] - r[0] >= 0.03 * w]  # 0.04w: nối chỗ đứt do nhãn giấy
    if len(runs) < len(legs):
        return None
    if len(runs) > len(legs):  # giữ các dải rộng nhất (mặt hông trong thường hẹp)
        runs = sorted(sorted(runs, key=lambda r: r[0] - r[1])[:len(legs)])

    # hàng: từng chân đo mép trên/dưới (đoạn màu pallet dài nhất chứa dải cột ở trên)
    spans = []
    mid_band = (r0 + r1) // 2
    for c0, c1 in runs:
        cw = c1 - c0
        rf = m[:, c0 + cw // 5:c1 - cw // 5 or c1].mean(1)
        segs = [sg for sg in _runs(rf > 0.5, 3) if sg[0] <= mid_band < sg[1]]
        if not segs:
            return None
        spans.append(segs[0])
    left, right = X1 + runs[0][0], X1 + runs[-1][1]
    top, bot = Y1 + min(sp[0] for sp in spans), Y1 + max(sp[1] for sp in spans)

    # chỉ số hình học (để chấm tự tin): màu pallet tràn ra ngoài box = box cụt
    band = m[r0:r1]
    lo = band[:, max(0, runs[0][0] - 25):max(0, runs[0][0] - 4)]
    hi = band[:, runs[-1][1] + 4:runs[-1][1] + 25]
    trunc = max(lo.mean() if lo.size else 0.0, hi.mean() if hi.size else 0.0)
    widths = [r[1] - r[0] for r in runs]
    xc = [(r[0] + r[1]) / 2 for r in runs]
    tu = [t[i, 0] for i, _ in legs]
    mid_dev = 0.0
    if len(runs) >= 3 and xc[-1] > xc[0]:
        for k in range(1, len(runs) - 1):
            exp = (tu[k] - tu[0]) / max(1e-6, tu[-1] - tu[0])
            mid_dev = max(mid_dev, abs((xc[k] - xc[0]) / (xc[-1] - xc[0]) - exp))
    q = dict(trunc=float(trunc), width_ratio=float(min(widths) / max(widths)), mid_dev=float(mid_dev))

    # bù độ lệch giữa mép dò được và cách người gán vẽ box (học từ ảnh mẫu, xem calibrate_box)
    left, top, right, bot = left + off[0], top + off[1], right + off[2], bot + off[3]
    nw, nh = right - left, bot - top
    # chiều cao được co tới 55%: box detector hay lấn lên đáy thùng hàng (vd. frame 40: 132px -> 84px)
    if nw <= 0 or nh <= 0 or abs(nw - w) / w > max_change or nh > (1 + max_change) * h or nh < 0.45 * h:
        return None

    kps = [None] * len(t)
    for (i, j), (c0, c1), (s0, s1) in zip(legs, runs, spans):
        f0, f1 = leg_front(m[s0:], c0, c1, 0, s1 - s0)  # tâm theo mặt trước chân, bỏ mặt hông
        x = float(X1 + (f0 + f1) / 2)
        lt, lb = Y1 + s0 + off[1], Y1 + s1 + off[3]  # mép trên/dưới riêng của chân này
        kps[i] = [x, float(lt + t[i, 1] * (lb - lt)), 2]
        kps[j] = [x, float(lt + t[j, 1] * (lb - lt)), 2]
    return [float(left), float(top), float(right), float(bot)], kps, q


def calibrate_box(items, tmpl, cm):
    """Học độ lệch (trái, trên, phải, dưới) giữa box người gán và box dò theo chân pallet, trên ảnh mẫu.
    items: list[(img_rgb, gt_boxes)]. Ghi vào cm["off"] (trung vị, pixel)."""
    if not cm:
        return cm
    d = []
    for img, gts in items:
        for g in gts:
            r = fit_legs(img, g, tmpl, cm)
            r = r and (fit_legs(img, r[0], tmpl, cm) or r)
            if r:
                d.append(np.array(g) - np.array(r[0]))
    cm = dict(cm)
    cm["off"] = tuple(float(v) for v in np.median(d, axis=0)) if d else (0, 0, 0, 0)
    return cm


def geom_score(q) -> float:
    """0..1: box không cụt, 3 chân rộng tương đương, chân giữa đúng vị trí.
    Không dò được chân (đặt điểm theo template) -> tối đa 0.2."""
    if not q:
        return 0.5
    p_trunc = np.clip(1 - q["trunc"] / 0.3, 0, 1)            # >=30% cột ngoài box có màu pallet -> 0
    if q.get("template"):
        return float(min(0.2, p_trunc))
    if q.get("exemplar"):  # mượn bố cục mẫu: tin theo độ giống mẫu (0.8 -> 0.3, 0.95 -> 0.8)
        return float(min(0.3 + 0.5 * np.clip((q["sim"] - 0.8) / 0.15, 0, 1), p_trunc))
    p_width = np.clip((q["width_ratio"] - 0.3) / 0.3, 0, 1)  # chân hẹp nhất <30% chân rộng nhất -> 0
    p_mid = np.clip(1 - q["mid_dev"] / 0.1, 0, 1)            # chân giữa lệch >10% bề ngang -> 0
    return float(min(p_trunc, p_width, p_mid))


def leg_front(m, c0, c1, row0, leg_h, side=None):
    """Thu dải chân [c0, c1) (cột trong mặt nạ m) về MẶT TRƯỚC của chân.
    Nhìn hơi chéo thì thấy cả mặt hông trong của chân; mặt hông chạy lùi về sau nên đáy của nó cao dần lên,
    còn mặt trước gần camera nhất -> đáy thấp nhất và phẳng. Giữ đoạn cột liền nhau dài nhất có đáy
    >= (đáy thấp nhất - 10% chiều cao chân). row0: hàng bắt đầu tìm đáy (dưới mặt pallet)."""
    if c1 - c0 < 4:
        return c0, c1
    sub = m[row0:, c0:c1] > 0
    has = sub.any(0)
    bot = np.where(has, sub.shape[0] - 1 - np.argmax(sub[::-1], axis=0), -1).astype(float)
    if has.sum() < 3:
        return c0, c1
    bot = np.array([np.median(bot[max(0, i - 2):i + 3]) for i in range(len(bot))])  # lọc nhiễu
    ref = np.percentile(bot[has], 90)
    segs = _runs(bot >= ref - max(3.0, 0.1 * leg_h), 2)
    if not segs:
        return c0, c1
    if side == "left":     # chân trái: mặt hông ở bên phải -> giữ đoạn chứa mép ngoài (trái), chỉ cắt phía phải
        f0, f1 = (0, max(r[1] for r in segs if r[0] <= 2)) if any(r[0] <= 2 for r in segs) else (0, c1 - c0)
    elif side == "right":  # chân phải: ngược lại
        n = c1 - c0
        f0, f1 = (min(r[0] for r in segs if r[1] >= n - 2), n) if any(r[1] >= n - 2 for r in segs) else (0, n)
    else:
        return c0, c1      # chân giữa: không tách (không thấy mặt hông rõ, tách dễ cắt nhầm)
    if f1 - f0 < 0.4 * (c1 - c0):  # tách không chắc -> giữ cả dải
        return c0, c1
    return c0 + f0, c0 + f1


def bright_part(vband, c0, c1, rel=0.8):
    """Mặt trước chân là phần SÁNG; mặt hông (nhìn chéo) nằm trong bóng nên tối.
    Giữ đoạn cột liền nhau dài nhất có độ sáng >= rel * độ sáng cao (p90) của chân; quá ngắn (< 35%) thì giữ cả dải.
    Vd. frame_000321 chân giữa: 639-652 tối (61-82), 658-718 sáng (~115) -> giữ 658-718."""
    if c1 - c0 < 6:
        return c0, c1
    prof = np.convolve(vband[:, c0:c1].astype(np.float32).mean(0), np.ones(3) / 3, mode="same")
    ref = np.percentile(prof, 90)
    segs = _runs(prof >= rel * ref, 2)
    if not segs:
        return c0, c1
    f0, f1 = max(segs, key=lambda r: r[1] - r[0])
    if f1 - f0 < 0.35 * (c1 - c0):
        return c0, c1
    return c0 + f0, c0 + f1


def cut_side_face(lab_band, c0, c1, side, min_diff=4.0):
    """Cắt mặt hông của chân theo MÉP ĐỔI MÀU (mặt hông có thể tối hơn hoặc sáng hơn mặt trước).
    side = phía có mặt hông: 'left' | 'right' (phía hướng về giữa ảnh, vì camera nằm giữa ảnh).
    Tìm điểm chia trong 8-45% dải ở phía đó, nơi màu Lab trung bình 2 bên khác nhau nhất; chỉ cắt khi khác rõ."""
    n = c1 - c0
    if side not in ("left", "right") or n < 12:
        return c0, c1
    prof = lab_band[:, c0:c1].astype(np.float32).mean(0)                 # (n, 3)
    prof = np.stack([np.convolve(prof[:, i], np.ones(3) / 3, mode="same") for i in range(3)], 1)
    w = max(3, n // 10)
    diff = np.zeros(n)
    for q in range(w, n - w):
        diff[q] = np.linalg.norm(prof[q - w:q].mean(0) - prof[q:q + w].mean(0))
    lo, hi = (int(0.08 * n), int(0.45 * n)) if side == "left" else (int(0.55 * n), int(0.92 * n))
    lo, hi = max(lo, w), min(hi, n - w)
    if hi <= lo:
        return c0, c1
    q = lo + int(np.argmax(diff[lo:hi]))
    base = np.median(diff[w:n - w]) if n > 2 * w else 0
    if diff[q] < max(min_diff, 2.0 * base):
        return c0, c1
    return (c0 + q, c1) if side == "left" else (c0, c0 + q)


def leg_runs(img_rgb, ann, cm, min_frac=0.6):
    """Đo dải cột (mặt trước) của từng chân quanh 1 nhãn. Trả về (legs, [ (x0, x1) | None theo từng chân ])."""
    H, W = img_rgb.shape[:2]
    k = ann.get("kps") or []
    legs = _legs_of([[x, y] for x, y, *_ in k]) if k else None
    if not legs or len(legs) < 2:
        return None, []
    xs = [(k[i][0] + k[j][0]) / 2 for i, j in legs]
    S = (max(xs) - min(xs)) / (len(legs) - 1)
    if S < 8:
        return legs, [None] * len(legs)
    y_top = np.mean([k[i][1] for i, _ in legs]); y_bot = np.mean([k[j][1] for _, j in legs])
    hh = max(4.0, y_bot - y_top)
    r0, r1 = max(0, int(y_top + 0.35 * hh)), min(H, int(y_bot + 0.05 * hh))
    X0, X1 = int(max(0, min(xs) - 0.7 * S)), int(min(W, max(xs) + 0.7 * S))
    R1 = int(min(H, y_bot + 0.5 * hh))
    if r1 - r0 < 3 or X1 - X0 < 10:
        return legs, [None] * len(legs)
    mfull = pallet_mask(img_rgb[r0:R1, X0:X1], cm)
    vband = cv2.cvtColor(img_rgb[r0:r1, X0:X1], cv2.COLOR_RGB2HSV)[..., 2]
    lab_band = cv2.cvtColor(img_rgb[r0:r1, X0:X1], cv2.COLOR_RGB2LAB)
    col = np.convolve(mfull[:r1 - r0].mean(0), np.ones(3) / 3, mode="same")
    # nối đoạn đứt <= 15% khoảng cách chân NẾU chỗ đứt vẫn còn một phần màu pallet (nhãn giấy che 1 phần chân);
    # khe nền thật (không có màu pallet) thì không nối -> không dính cột kệ xanh cạnh pallet
    raw = _runs(col > min_frac, 3)
    runs = []
    for r in raw:
        if runs and r[0] - runs[-1][1] <= 0.15 * S and col[runs[-1][1]:r[0]].min(initial=1.0) >= 0.2:
            runs[-1] = [runs[-1][0], r[1]]
        else:
            runs.append(list(r))
    runs = [r for r in runs if 0.12 * S <= r[1] - r[0] <= 0.9 * S]
    out = []
    for li, xc in enumerate(xs):
        cand = [(abs(X0 + (r[0] + r[1]) / 2 - xc), r) for r in runs]
        cand = [c for c in cand if c[0] <= 0.3 * S]
        if not cand:
            out.append(None); continue
        r = min(cand)[1]
        side = "left" if li == 0 else "right" if li == len(xs) - 1 else None
        b0, b1 = bright_part(vband, r[0], r[1])            # mặt trước = phần sáng, bỏ mặt hông tối
        f0, f1 = leg_front(mfull, b0, b1, 0, hh, side)      # chân biên: bỏ thêm mặt hông theo đáy
        # mặt hông nằm ở phía hướng về giữa ảnh (camera giữa ảnh); cắt theo mép đổi màu (tối hơn hay sáng hơn)
        if abs(xc - W / 2) > 0.1 * S:
            f0, f1 = cut_side_face(lab_band, f0, f1, "left" if xc > W / 2 else "right")
        out.append((X0 + f0, X0 + f1))
    return legs, out


def learn_leg_rho(items, cm):
    """Học vị trí người dùng đặt điểm trong dải chân: rho = (x điểm - mép trái dải) / bề ngang dải, theo từng chân
    (trái / giữa / phải). Vd. nhìn hơi chéo, chân trái thấy cả mặt hông bên phải -> người dùng đặt lệch trái (rho < 0.5).
    items: list[(img_rgb, ann)]. Trả về list trung vị theo chân, hoặc None."""
    vals = {}
    for img, ann in items:
        c = cm or learn_pallet_color([(img, [ann.get("kps")])])  # cm=None: học màu riêng từng ảnh
        if not c:
            continue
        legs, runs = leg_runs(img, ann, c)
        if not legs:
            continue
        k = ann["kps"]
        for li, ((i, j), r) in enumerate(zip(legs, runs)):
            if r and r[1] - r[0] > 3:
                vals.setdefault(li, []).append(((k[i][0] + k[j][0]) / 2 - r[0]) / (r[1] - r[0]))
    if not vals:
        return None
    n = max(vals) + 1
    return [float(np.clip(np.median(vals[li]), 0.2, 0.8)) if li in vals else 0.5 for li in range(n)]


def snap_to_legs(img_rgb, anns, cm, min_frac=0.6):
    """Nắn nhãn vào chân pallet thật (theo màu), chống trôi khi bám qua nhiều frame.
    Mỗi chân: tìm dải cột màu pallet gần tâm chân hiện tại (trong ±30% khoảng cách 2 chân), dời cặp điểm về giữa dải.
    Chân nào không tìm thấy thì giữ nguyên. Box giữ nguyên. Trả về (anns mới, số chân đã nắn)."""
    if not cm:
        return anns, 0
    rho = cm.get("rho") or []
    out, n_snap = [], 0
    for a in anns:
        k = [list(p) for p in (a.get("kps") or [])]
        legs, runs = leg_runs(img_rgb, a, cm, min_frac)
        if not legs:
            out.append(a); continue
        for li, ((i, j), r) in enumerate(zip(legs, runs)):
            if not r:
                continue
            xc = (k[i][0] + k[j][0]) / 2
            nx = r[0] + (rho[li] if li < len(rho) else 0.5) * (r[1] - r[0])  # vị trí học từ ảnh duyệt
            for t in (i, j):
                k[t][0] += nx - xc
            n_snap += 1
        # chỉ dời điểm; KHÔNG co giãn box theo tâm chân (tâm chân lệch vài px -> mép box xa bị kéo lệch nhiều,
        # vd. frame_000173 box co 9px trái). Box chỉnh riêng theo mép pallet (pallet_extent) trong propagate_video.
        out.append(dict(bbox=list(a["bbox"]), kps=[[float(x), float(y), int(v)] for x, y, v in k]))
    return out, n_snap


def pallet_extent(img_rgb, ann, cm, min_frac=0.6):
    """Mép pallet đo theo màu quanh 1 nhãn: trái/phải = mép ngoài 2 chân biên, trên = mép trên mặt pallet,
    dưới = đáy chân. Trả về [x1, y1, x2, y2] hoặc None."""
    if not cm:
        return None
    k = ann.get("kps") or []
    legs = _legs_of([[x, y] for x, y, *_ in k]) if k else None
    if not legs or len(legs) < 2:
        return None
    H, W = img_rgb.shape[:2]
    xs = [(k[i][0] + k[j][0]) / 2 for i, j in legs]
    S = (max(xs) - min(xs)) / (len(legs) - 1)
    y_top = np.mean([k[i][1] for i, _ in legs]); y_bot = np.mean([k[j][1] for _, j in legs])
    hh = max(4.0, y_bot - y_top)
    X0, X1 = int(max(0, min(xs) - 0.8 * S)), int(min(W, max(xs) + 0.8 * S))
    Y0, Y1 = int(max(0, y_top - 1.5 * hh)), int(min(H, y_bot + 1.0 * hh))
    if X1 - X0 < 10 or Y1 - Y0 < 6:
        return None
    m = pallet_mask(img_rgb[Y0:Y1, X0:X1], cm)
    r0, r1 = int(y_top + 0.35 * hh) - Y0, int(y_bot + 0.05 * hh) - Y0
    col = np.convolve(m[max(0, r0):max(1, r1)].mean(0), np.ones(3) / 3, mode="same")
    runs = [r for r in _runs(col > min_frac, 3) if r[1] - r[0] >= 0.12 * S]
    # chân biên = dải gần tâm chân ngoài cùng nhất
    near = lambda xc: min(runs, key=lambda r: abs(X0 + (r[0] + r[1]) / 2 - xc)) if runs else None
    rl, rr = near(xs[0]), near(xs[-1])
    if rl is None or rr is None or rl == rr or abs(X0 + (rl[0] + rl[1]) / 2 - xs[0]) > 0.4 * S \
            or abs(X0 + (rr[0] + rr[1]) / 2 - xs[-1]) > 0.4 * S:
        return None
    c0, c1 = rl[0], rr[1]
    row = m[:, c0:c1].mean(1)
    legs_frac = sum(r[1] - r[0] for r in runs) / max(1, c1 - c0)
    mid = (max(0, r0) + max(1, r1)) // 2
    top_seg = [sg for sg in _runs(row > 0.6, 3) if sg[0] <= mid]
    bot_rows = np.where(row > 0.5 * legs_frac)[0]
    if not top_seg or not len(bot_rows):
        return None
    return [float(X0 + c0), float(Y0 + top_seg[-1][0]), float(X0 + c1), float(Y0 + bot_rows[-1] + 1)]
