"""Pipeline đánh nhãn 1 ảnh: detector -> lọc theo mẫu -> tinh chỉnh -> keypoint -> điểm tự tin; đánh giá leave-one-out."""
import cv2
import numpy as np
from PIL import Image

from .geometry import box_to_keypoints, iou, nms, place_layout, refine, regularize_template, square_crop
from .legs import calibrate_box, edge_spill, fit_legs, geom_score, learn_pallet_color, snap_to_legs
from .models import _Cached, make_detector, make_embedder


def keypoints_for(img_rgb, boxes, thetas, tmpl, cm, max_deg, layouts=None, layout_sim=0.8, raw_boxes=None,
                  strong_sim=0.9):
    """Box + keypoint cuối cùng cho 1 ảnh, theo thứ tự ưu tiên:
      0. 'exemplar' nếu có ảnh duyệt rất giống (sim >= strong_sim): đo trên 10 ảnh duyệt, mượn mẫu lệch 2-5px
                    trong khi dò chân lệch 9-12px
      1. 'legs'     dò chân pallet theo màu, hình học ổn (pallet nhìn gần thẳng)
      2. 'exemplar' mượn box + điểm của ảnh đã duyệt có box detector giống nhất (layouts[i] = (layout, sim),
                    sim >= layout_sim), tính theo box detector thô raw_boxes[i]
                    -> pallet nhìn chéo theo đúng cách người dùng gán (vd. chỉ mặt hướng về càng xe)
      3. 'legs'     (hình học kém) hoặc 'template' (bố cục trung bình) nếu không còn cách nào
    Trả về (boxes, kps_list, modes, quals)."""
    H, W = img_rgb.shape[:2]
    out_b, out_k, modes, quals = [], [], [], []
    for bi, (b, th) in enumerate(zip(boxes, thetas)):
        lay = layouts[bi] if layouts and bi < len(layouts) else None
        off = (cm or {}).get("off", (0, 0, 0, 0))
        r = fit_legs(img_rgb, b, tmpl, cm) if (th is None or abs(th) <= max_deg) else None
        if r:  # lượt 2: dải dò chân tính theo box vừa tìm (box detector thường lấn lên thùng hàng)
            r = fit_legs(img_rgb, r[0], tmpl, cm, off=off) or None
        q = None
        if r:
            q = dict(r[2]); q["trunc"] = max(q["trunc"], edge_spill(img_rgb, r[0], cm))
        lay_ok = lay is not None and len(lay[0]["kps"]) == len(tmpl)
        if lay_ok and lay[1] >= strong_sim:  # có ảnh duyệt rất giống -> theo đúng cách người dùng gán
            rb = raw_boxes[bi] if raw_boxes and bi < len(raw_boxes) else b
            nb, nk = place_layout(rb, lay[0], W, H)
            if cm:  # mượn bố cục xong thì nắn từng cặp điểm vào giữa chân thật
                nk = snap_to_legs(img_rgb, [dict(bbox=nb, kps=nk)], cm)[0][0]["kps"]
            out_b.append(nb); out_k.append(nk); modes.append("exemplar")
            quals.append(dict(exemplar=True, sim=lay[1], trunc=edge_spill(img_rgb, nb, cm) if cm else 0.0))
        elif r and geom_score(q) >= 0.5:
            out_b.append(r[0]); out_k.append(r[1]); modes.append("legs"); quals.append(q)
        elif lay is not None and lay[1] >= layout_sim and len(lay[0]["kps"]) == len(tmpl):
            rb = raw_boxes[bi] if raw_boxes and bi < len(raw_boxes) else b
            nb, nk = place_layout(rb, lay[0], W, H)
            if cm:  # mượn bố cục xong thì nắn từng cặp điểm vào giữa chân thật
                nk = snap_to_legs(img_rgb, [dict(bbox=nb, kps=nk)], cm)[0][0]["kps"]
            out_b.append(nb); out_k.append(nk); modes.append("exemplar")
            quals.append(dict(exemplar=True, sim=lay[1], trunc=edge_spill(img_rgb, nb, cm) if cm else 0.0))
        elif r:
            out_b.append(r[0]); out_k.append(r[1]); modes.append("legs"); quals.append(q)
        else:
            out_b.append(b); out_k.append(box_to_keypoints(b, th, tmpl, W, H)); modes.append("template")
            quals.append(dict(template=True, trunc=edge_spill(img_rgb, b, cm)) if cm else None)
    return out_b, out_k, modes, quals


class Pipeline:
    def __init__(self, args, detector=None, embedder=None):
        self.a = args
        dev = getattr(args, "device", None)
        self.det = _Cached(detector or make_detector(args.det_model, args.prompt, getattr(args, "det_type", "auto"), dev))
        self.emb = embedder or make_embedder(args.emb_model, dev)
        self.pos = np.zeros((0, 1), np.float32)  # embedding box mẫu
        self.lay, self.lay_emb = [], np.zeros((0, 1), np.float32)  # nhãn tay tính theo box detector
        self.neg = np.zeros((0, 1), np.float32)  # embedding box SAI trong ảnh mẫu

    def build_exemplars(self, seeds, seed_kps=None, progress=None):
        """seeds: list[(img_rgb, gt_boxes)]. Box ứng viên lệch GT (IoU<0.3) làm mẫu âm
        -> giúp loại kiểu lỗi box nguyên kiện hàng thay vì chỉ đế pallet.
        seed_kps (tuỳ chọn, cùng thứ tự): keypoint của từng box -> lưu bố cục (u, v) theo box của từng mẫu
        để ảnh mới mượn bố cục của mẫu giống nhất (xem nearest_layout)."""
        pos, neg, lay_crops = [], [], []
        self.lay = []
        for k, (img, gts) in enumerate(seeds):
            if progress:
                progress(k, len(seeds))
            pos += [square_crop(img, b) for b in gts]
            cands, _ = self.det(Image.fromarray(img), self.a.det_thr)
            for j, g in enumerate(gts):
                kp = seed_kps[k][j] if seed_kps and k < len(seed_kps) and j < len(seed_kps[k]) else None
                ious = [iou(c, g) for c in cands]
                if not kp or not ious or max(ious) < 0.3:
                    continue
                d = cands[int(np.argmax(ious))]  # box detector ứng với nhãn tay này
                dw, dh = d[2] - d[0], d[3] - d[1]
                if dw <= 0 or dh <= 0:
                    continue
                rel = lambda x, y: [(x - d[0]) / dw, (y - d[1]) / dh]
                self.lay.append(dict(box=rel(g[0], g[1]) + rel(g[2], g[3]), kps=[rel(x, y) for x, y, *_ in kp]))
                lay_crops.append(square_crop(img, d))
            neg += [square_crop(img, c) for c in cands
                    if all(iou(c, g) < 0.3 for g in gts)]
        self.pos = self.emb(pos)
        self.neg = self.emb(neg) if neg else np.zeros((0, self.pos.shape[1]), np.float32)
        self.lay_emb = self.emb(lay_crops) if lay_crops else np.zeros((0, self.pos.shape[1]), np.float32)

    def run(self, img_rgb):
        a = self.a
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        boxes, dscores = self.det(Image.fromarray(img_rgb), a.det_thr)
        if not boxes:
            return [], dict(n=0, route="review", reason="no_candidate")
        keep = nms(boxes, dscores)
        boxes = [boxes[i] for i in keep]
        dscores = [dscores[i] for i in keep]

        E = self.emb([square_crop(img_rgb, b) for b in boxes])
        sim_pos = (E @ self.pos.T).max(1)
        sim_neg = (E @ self.neg.T).max(1) if len(self.neg) else np.full(len(E), -1.0)

        chosen = [i for i in range(len(boxes)) if sim_pos[i] >= a.sim_thr and sim_pos[i] > sim_neg[i]]
        if not chosen:  # vẫn gợi ý box cho người duyệt: giống mẫu dương nhất NHƯNG xa mẫu âm
            chosen = [int(np.argmax(sim_pos - sim_neg))]  # (chỉ argmax sim_pos sẽ chọn nhầm càng xe)
            forced = True
        else:
            forced = False
        max_n = getattr(a, "max_per_image", 0) or 0
        if max_n > 0:  # ảnh mẫu chỉ gán pallet phía trước -> giữ box giống mẫu nhất
            chosen = sorted(chosen, key=lambda i: -sim_pos[i])[:max_n]

        out, thetas = [], []
        for i in chosen:
            b, th = refine(gray, boxes[i], pad=getattr(a, "refine_pad", 0.08))
            out.append(b)
            thetas.append(th)

        easy = (not forced
                and all(t is not None and abs(t) <= a.easy_deg for t in thetas)
                and min(sim_pos[i] for i in chosen) >= a.easy_sim
                and min(dscores[i] for i in chosen) >= a.easy_det)
        info = dict(
            embs=[E[i] for i in chosen],
            raw_boxes=[list(boxes[i]) for i in chosen],
            thetas=thetas,
            sims=[float(sim_pos[i]) for i in chosen],
            dets=[float(dscores[i]) for i in chosen],
            forced=forced,
            n=len(out),
            route="easy" if easy else "review",
            reason="" if easy else ("low_similarity" if forced else "tilt_or_low_score"),
            theta=";".join("" if t is None else f"{t:.1f}" for t in thetas),
            sim=";".join(f"{sim_pos[i]:.3f}" for i in chosen),
            det=";".join(f"{dscores[i]:.3f}" for i in chosen),
        )
        return out, info

    def nearest_layout(self, emb):
        """Nhãn tay (box + keypoint, tính theo box detector) của ảnh mẫu có box detector giống box này nhất.
        So crop box detector với crop box detector -> cùng kiểu (vd. cùng ôm thừa mặt hông khi nhìn chéo).
        Trả về (layout, sim) hoặc None."""
        if emb is None or not len(self.lay):
            return None
        sims = self.lay_emb @ emb
        i = int(np.argmax(sims))
        return self.lay[i], float(sims[i])


def confidence(info, modes, easy_deg=5.0, quals=None) -> float:
    """Điểm tự tin 0..1 cho 1 ảnh (để xếp ảnh cần duyệt lên trước). Ghép đơn giản, dễ giải thích:
    50% giống ảnh mẫu (DINOv2), 20% điểm detector, 20% dò được chân pallet, 10% độ thẳng;
    nhân thêm (0.4 + 0.6 * điểm hình học) — xem geom_score.
    Box "ép chọn" (không box nào đạt ngưỡng giống mẫu) bị chia đôi. Không có box -> 0."""
    if not info.get("n"):
        return 0.0
    sim = min(info.get("sims") or [0.0])
    det = min(info.get("dets") or [0.0])
    th = info.get("thetas") or [None]
    c = (0.5 * float(np.clip((sim - 0.5) / 0.45, 0, 1))
         + 0.2 * float(np.clip(det / 0.45, 0, 1))
         + 0.2 * (1.0 if modes and all(m in ("legs", "exemplar", "track") for m in modes) else 0.0)
         + 0.1 * (0.0 if any(t is None or abs(t) > easy_deg for t in th)
                  else 1 - max(abs(t) for t in th) / (2 * easy_deg)))
    if info.get("forced"):
        c *= 0.5
    if quals:  # hình học bất thường (box cụt, chân lệch) kéo điểm xuống tới 40%
        c *= 0.4 + 0.6 * min(geom_score(q) for q in quals)
    return round(c, 3)


def seed_eval(pipe: Pipeline, seeds, iou_easy, iou_hard, seed_kps=None, straighten=False,
              legs=True, deg=5.0, names=None) -> str:
    """Leave-one-out: mỗi lần bỏ 1 ảnh mẫu ra làm ảnh test.
    seed_kps: list (theo seeds) các list keypoint GT (theo box) để đo sai số keypoint (pixel)."""
    stat = {"easy": [0, 0], "review": [0, 0]}  # [đúng, tổng box GT]
    kp_err, detail = [], []
    names = names or [f"#{k}" for k in range(len(seeds))]
    for k in range(len(seeds)):
        pipe.build_exemplars([s for j, s in enumerate(seeds) if j != k],
                             [sk for j, sk in enumerate(seed_kps) if j != k] if seed_kps else None)
        img, gts = seeds[k]
        pred, info = pipe.run(img)
        r = info["route"]
        thr = iou_easy if r == "easy" else iou_hard
        tmpl = None
        if seed_kps:
            uv = [[[(x - b[0]) / (b[2] - b[0]), (y - b[1]) / (b[3] - b[1])] for x, y, _ in kp]
                  for j, (_, bs) in enumerate(seeds) if j != k
                  for b, kp in zip(bs, seed_kps[j]) if kp]
            tmpl = np.mean(np.array(uv), axis=0) if uv else None
            if straighten:
                tmpl = regularize_template(tmpl)
            cm = learn_pallet_color([(im, seed_kps[j]) for j, (im, _) in enumerate(seeds) if j != k]) if legs else None
            cm = calibrate_box([sd for j, sd in enumerate(seeds) if j != k], tmpl, cm)
            if tmpl is not None:
                lay = [pipe.nearest_layout(e) for e in info.get("embs", [])]
                pred, pkps, modes, _ = keypoints_for(img, pred, info.get("thetas", [None] * len(pred)), tmpl, cm, deg, lay,
                                                     raw_boxes=info.get("raw_boxes"))
        for gi, g in enumerate(gts):
            stat[r][1] += 1
            ious = [iou(g, p) for p in pred]
            if ious and max(ious) >= thr:
                stat[r][0] += 1
            gk = seed_kps[k][gi] if seed_kps else None
            e_img = None
            if gk and ious and tmpl is not None:
                pi = int(np.argmax(ious))
                e = [float(np.hypot(a[0] - b[0], a[1] - b[1])) for a, b in zip(pkps[pi], gk)]
                kp_err += e
                e_img = (np.mean(e), modes[pi])
            detail.append(f"    {names[k]:32s} IoU {max(ious) if ious else 0:.2f}"
                          + (f"  keypoint lệch TB {e_img[0]:5.1f}px  ({e_img[1]})" if e_img else ""))
    lines = [f"Leave-one-out trên {len(seeds)} ảnh mẫu"]
    for r, (ok, tot) in stat.items():
        acc = f"{100 * ok / tot:.1f}%" if tot else "n/a"
        lines.append(f"  {r:7s}: {ok}/{tot} box đúng ({acc}), IoU >= {iou_easy if r == 'easy' else iou_hard}")
    if kp_err:
        e = np.array(kp_err)
        lines.append(f"  keypoint: sai số trung bình {e.mean():.1f}px, trung vị {np.median(e):.1f}px, "
                     f"lớn nhất {e.max():.1f}px ({len(e)} điểm)")
    lines.append("  (ít ảnh mẫu thì con số chỉ mang tính tham khảo)")
    lines += ["  Từng ảnh (bỏ ảnh đó ra, đánh nhãn bằng các ảnh còn lại):"] + detail
    return "\n".join(lines)
