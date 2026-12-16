"""Bám nhãn theo video (optical flow, chỉ điểm trên pallet, nắn vào chân), không cần GPU."""
import re
from pathlib import Path

import cv2
import numpy as np

from .legs import learn_leg_rho, learn_pallet_color, pallet_extent, pallet_mask, snap_to_legs


def video_key(name: str):
    """video_color_001_000032.png -> ('video_color_001', 32); không đúng mẫu -> None."""
    m = re.match(r"^(.*)_(\d+)\.\w+$", Path(name).name)
    return (m.group(1), int(m.group(2))) if m else None


def track_step(gray_a, gray_b, anns, max_scale=0.15, max_rot_deg=3.0, feat_mask=None):
    """Dời nhãn từ frame a sang b, KHÔNG làm xô lệch chân.
    - Điểm đặc trưng chỉ lấy ở dải mặt trước pallet (giữa hàng điểm trên và hàng điểm dưới, nới nhẹ);
      bỏ mặt trên có lỗ (mặt phẳng nằm ngang) và nền/giá kệ quanh pallet.
    - Mô hình: dời + co giãn đều + xoay nhẹ (4 bậc tự do, estimateAffinePartial2D + RANSAC).
      Homography (8 bậc) khớp lẫn mặt trước / mặt trên / nền nhìn qua lỗ -> sinh xô (shear),
      cộng dồn qua 20 frame làm chân "chèo" (đo: độ nghiêng chân 0.01 -> 0.28).
    Trả về (anns_mới, tỉ lệ điểm tốt) hoặc None nếu bám không tin cậy."""
    H, W = gray_a.shape
    out, ratios = [], []
    lk = dict(winSize=(31, 31), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    for a in anns:
        x1, y1, x2, y2 = a["bbox"]
        w, h = x2 - x1, y2 - y1
        kps = a.get("kps") or []
        mask = np.zeros_like(gray_a)
        if kps:  # dải mặt trước: bao các keypoint, nới 4% ngang / 15% dọc
            kx, ky = np.array([k[0] for k in kps]), np.array([k[1] for k in kps])
            bw, bh = kx.max() - kx.min(), ky.max() - ky.min()
            mx1, mx2 = kx.min() - 0.04 * bw - 6, kx.max() + 0.04 * bw + 6
            my1, my2 = ky.min() - 0.15 * bh - 3, ky.max() + 0.15 * bh + 3
        else:
            mx1, my1, mx2, my2 = x1, y1, x2, y2
        mask[int(max(0, my1)):int(min(H, my2)), int(max(0, mx1)):int(min(W, mx2))] = 255
        pts = None
        if feat_mask is not None:  # ưu tiên điểm trên pallet + mép pallet (nền/giá kệ sau lỗ to ra chậm hơn pallet)
            pts = cv2.goodFeaturesToTrack(gray_a, 400, 0.01, 4, mask=cv2.bitwise_and(mask, feat_mask))
            if pts is not None and len(pts) < 10:
                pts = None
        if pts is None:
            pts = cv2.goodFeaturesToTrack(gray_a, 400, 0.01, 4, mask=mask)
        if pts is None or len(pts) < 10:
            return None
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, pts, None, **lk)
        p0, st2, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, p1, None, **lk)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((p0 - pts).reshape(-1, 2), axis=1) < 1.0)
        if good.sum() < 10:
            return None
        M, inl = cv2.estimateAffinePartial2D(pts[good], p1[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if M is None or inl is None or inl.sum() < 8:
            return None
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        if abs(scale - 1) > max_scale or abs(rot) > max_rot_deg:
            return None  # đổi cỡ / xoay quá nhanh giữa 2 frame -> bám hỏng
        f = lambda P: cv2.transform(np.float32(P).reshape(-1, 1, 2), M).reshape(-1, 2)
        c = f([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        nb = [float(np.clip(c[:, 0].min(), 0, W - 1)), float(np.clip(c[:, 1].min(), 0, H - 1)),
              float(np.clip(c[:, 0].max(), 0, W - 1)), float(np.clip(c[:, 1].max(), 0, H - 1))]
        nk = []
        if kps:
            k = f([[x, y] for x, y, _ in kps])
            nk = [[float(np.clip(x, 0, W - 1)), float(np.clip(y, 0, H - 1)), int(v)] for (x, y), (_, _, v) in zip(k, kps)]
        out.append(dict(bbox=nb, kps=nk))
        ratios.append(float(inl.sum()) / len(pts))
    return out, (min(ratios) if ratios else 0.0)


def propagate_video(records, load_img, anchor_conf=0.65, replace_below=0.6, max_steps=20, decay=0.97,
                    progress=None, snap=True, rho=None):
    """Bám nhãn theo video cho ảnh kém tự tin.
    records: {tên ảnh: {status, conf, anns:[{bbox, kps}], reason}} (định dạng webapp), sửa tại chỗ.
    load_img(tên) -> ảnh BGR (cv2.imread). Mỗi bước: bám (điểm đặc trưng trên pallet) rồi nắn điểm vào chân thật
    theo màu pallet học từ frame mốc (snap=True) -> không trôi dần qua nhiều frame.
    Mốc = ảnh đã duyệt tay hoặc tự động có conf >= anchor_conf. Từ mỗi mốc bám xuôi/ngược tối đa max_steps
    frame liên tiếp (dừng ở mốc kế tiếp). Ảnh có conf < replace_below được thay bằng nhãn bám nếu điểm bám cao hơn.
    Điểm bám = điểm mốc (ảnh duyệt tay = 0.95) * decay^số bước * min(1, tỉ lệ điểm tốt / 0.5).
    Trả về số ảnh được thay."""
    groups = {}
    for n in records:
        k = video_key(n)
        if k:
            groups.setdefault(k[0], []).append((k[1], n))
    best = {}  # tên -> (điểm, anns, mốc, số bước)
    if snap and rho is None:  # vị trí người dùng đặt điểm trong chân, học từ mọi ảnh đã duyệt (model có sẵn thì dùng)
        man = [(n, r) for n, r in records.items() if r["status"] == "manual" and r["anns"]
               and all(len(a.get("kps") or []) for a in r["anns"])]
        rho = learn_leg_rho([(cv2.cvtColor(load_img(n), cv2.COLOR_BGR2RGB), a) for n, r in man[:60]
                             for a in r["anns"]], None)
    todo = sum(len(v) for v in groups.values())
    done = 0
    for vid, fr in groups.items():
        names = [n for _, n in sorted(fr)]
        def is_anchor(n):
            r = records[n]
            # nhãn bám không làm mốc (tránh lỗi bám truyền tiếp qua nhiều lần chạy)
            return bool(r["anns"]) and all(len(a.get("kps") or []) for a in r["anns"]) and (
                r["status"] == "manual" or (r["status"] == "auto" and r.get("mode") != "track"
                                            and (r.get("conf") or 0) >= anchor_conf))
        anchors = [i for i, n in enumerate(names) if is_anchor(n)]
        cache = {}
        def frame(i):  # -> (gray, rgb)
            if i not in cache:
                if len(cache) > 40:
                    cache.pop(next(iter(cache)))
                bgr = load_img(names[i])
                cache[i] = (cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            return cache[i]
        for ai in anchors:
            base = 0.95 if records[names[ai]]["status"] == "manual" else float(records[names[ai]]["conf"])
            cm = learn_pallet_color([(frame(ai)[1], [x.get("kps") for x in records[names[ai]]["anns"]])]) \
                if snap else None
            if cm:  # vị trí đặt điểm trong chân: theo chính ảnh mốc (cách gán ở đoạn video này), thiếu thì trung bình
                ra = learn_leg_rho([(frame(ai)[1], x) for x in records[names[ai]]["anns"]], cm) \
                    if records[names[ai]]["status"] == "manual" else None
                if ra or rho:
                    cm["rho"] = [(ra[t] if ra and t < len(ra) else rho[t] if rho and t < len(rho) else 0.5)
                                 for t in range(max(len(ra or []), len(rho or [])))]
            # độ lệch giữa box của mốc và mép pallet đo được ở mốc (= cách người dùng vẽ box ở video này)
            offs = []
            for x in records[names[ai]]["anns"]:
                e = pallet_extent(frame(ai)[1], x, cm) if cm else None
                offs.append(None if e is None else [bv - ev for bv, ev in zip(x["bbox"], e)])
            for d in (1, -1):
                anns, score, i = records[names[ai]]["anns"], base, ai
                for step in range(1, max_steps + 1):
                    j = i + d
                    if j < 0 or j >= len(names) or is_anchor(names[j]):
                        break
                    fm = None
                    if cm:
                        fm = cv2.dilate((pallet_mask(frame(i)[1], cm) * 255).astype(np.uint8), np.ones((7, 7), np.uint8))
                    r = track_step(frame(i)[0], frame(j)[0], anns, feat_mask=fm)
                    if r is None:
                        break
                    anns, ratio = r
                    if cm:
                        anns, _ = snap_to_legs(frame(j)[1], anns, cm)
                        for t, x in enumerate(anns):  # box = mép pallet đo được + độ lệch của mốc
                            off = offs[t] if t < len(offs) else None
                            e = pallet_extent(frame(j)[1], x, cm) if off else None
                            if e is None:
                                continue
                            nb = [ev + ov for ev, ov in zip(e, off)]
                            bw = x["bbox"][2] - x["bbox"][0]
                            if max(abs(nv - bv) for nv, bv in zip(nb, x["bbox"])) <= 0.08 * bw:  # chỉ chỉnh nhỏ
                                x["bbox"] = nb
                    score = score * decay * min(1.0, ratio / 0.5)
                    if score > best.get(names[j], (-1,))[0]:
                        best[names[j]] = (score, anns, names[ai], step)
                    i = j
        done += len(names)
        if progress:
            progress(done, todo)
    n_rep = 0
    for n, (score, anns, src, steps) in best.items():
        r = records[n]
        if r["status"] == "manual":
            continue
        # nhãn bám cũ luôn được tính lại (vd. bản bám cũ bằng homography làm chân bị chèo)
        cur = r.get("conf") if r["status"] == "auto" and r.get("mode") != "track" else None
        if cur is None or (cur < replace_below and score > cur):
            r.update(status="auto", anns=anns, conf=round(score, 3), mode="track",
                     reason=f"bám theo {src} ({steps} frame)")
            n_rep += 1
    return n_rep
