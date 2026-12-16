"""Dòng lệnh: autolabel --images ... (--seed ... | --model ...) --out ..."""
import argparse
import csv
import shutil
from pathlib import Path

import cv2
from PIL import Image
import imagehash

from .config import list_profiles, load_profile, profile_args
from .device import pick_device
from .dataio import SeedMeta, dedupe, draw_preview, extract_videos, list_images, load_rgb, load_seed_labels, orig_name, package, package_coco, yolo_lines
from .geometry import regularize_template
from .labelmodel import apply_label_model, load_label_model, pack_label_model, save_label_model
from .legs import calibrate_box, geom_score, learn_leg_rho, learn_pallet_color
from .pipeline import Pipeline, confidence, keypoints_for, seed_eval
from .tracking import propagate_video


def main(argv=None, detector=None, embedder=None):
    # profile quyết định model + ngưỡng mặc định; tham số dòng lệnh ghi đè profile
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--profile", default=None)
    pre.add_argument("--list-profiles", action="store_true")
    pa_, _ = pre.parse_known_args(argv)
    if pa_.list_profiles:
        for n, d in list_profiles():
            print(f"{n:14s} {d}")
        return
    prof = load_profile(pa_.profile)

    ap = argparse.ArgumentParser(description="Tự động đánh nhãn -> gói upload Roboflow (COCO keypoint hoặc YOLO)")
    ap.add_argument("--profile", default=None, help="profile cấu hình (mặc định 'pallet'); --list-profiles để xem")
    ap.add_argument("--list-profiles", action="store_true", help="liệt kê profile có sẵn rồi thoát")
    ap.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"],
                    help="mặc định auto: GPU nếu dùng được, không thì CPU (hoặc biến môi trường AUTOLABEL_DEVICE)")
    ap.add_argument("--det-type", default="auto", help="grounding-dino | owlv2 | plugin | auto")
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--seed", type=Path, nargs="+", default=[],
                    help="1 hoặc nhiều thư mục ảnh mẫu (vd. export gốc + zip đã giải nén của lượt trước)")
    ap.add_argument("--model", type=Path, help="thư mục model đã build (webapp_data/model hoặc --save-model): "
                    "dùng luôn, không đọc / đo lại ảnh mẫu; khi đó --seed không cần")
    ap.add_argument("--save-model", type=Path, help="lưu model học từ ảnh mẫu vào thư mục này để lần sau dùng --model")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prompt", default="pallet under the box",
                    help="prompt Grounding DINO; 'pallet' trơn cho điểm đế pallet thấp, dễ lẫn càng xe")
    ap.add_argument("--class-name", default="pallet")
    ap.add_argument("--det-model", default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--emb-model", default="facebook/dinov2-small")
    ap.add_argument("--det-thr", type=float, default=0.20, help="ngưỡng ứng viên (thấp để không sót)")
    ap.add_argument("--sim-thr", type=float, default=0.55, help="ngưỡng giống mẫu để giữ box")
    ap.add_argument("--refine-pad", type=float, default=0.08,
                    help="snap cạnh trong ±pad*kích thước box; 0.15 cũ làm mép trái bám nhầm vào chân pallet")
    ap.add_argument("--easy-deg", type=float, default=5.0)
    ap.add_argument("--easy-sim", type=float, default=0.70)
    ap.add_argument("--easy-det", type=float, default=0.35)
    ap.add_argument("--dedupe", type=int, default=4, help="khoảng cách pHash tối đa coi là trùng; 0 = tắt")
    ap.add_argument("--video-every", type=int, default=10)
    ap.add_argument("--iou-easy", type=float, default=0.8)
    ap.add_argument("--iou-hard", type=float, default=0.7)
    ap.add_argument("--skip", type=int, default=0, help="bỏ qua N ảnh đầu (đã chạy ở lượt trước)")
    ap.add_argument("--no-seed-in-zip", dest="seed_in_zip", action="store_false",
                    help="không gộp ảnh mẫu vào roboflow_easy.zip (tránh upload trùng ở các lượt sau)")
    ap.add_argument("--limit", type=int, default=0, help="chỉ xử lý N ảnh đầu (chạy thử); 0 = tất cả")
    ap.add_argument("--out-format", choices=["auto", "coco", "yolo"], default="auto",
                    help="auto: COCO có keypoints nếu ảnh mẫu có keypoints, không thì YOLO")
    ap.add_argument("--max-per-image", type=int, default=-1,
                    help="số pallet tối đa mỗi ảnh; -1 = bằng số box nhiều nhất trên 1 ảnh mẫu; 0 = không giới hạn")
    ap.add_argument("--no-kp-straighten", dest="kp_straighten", action="store_false",
                    help="giữ nguyên độ nghiêng của nhãn mẫu (mặc định: nắn thẳng chân/hàng keypoint)")
    ap.add_argument("--legs", dest="legs", action="store_true", help="bật luật riêng cho pallet (ghi đè profile)")
    ap.add_argument("--no-legs", dest="legs", action="store_false",
                    help="không dò chân pallet theo màu, chỉ đặt keypoint theo template")
    ap.add_argument("--no-track", dest="track", action="store_false",
                    help="tắt bám nhãn theo video (ảnh kém tự tin lấy nhãn từ frame tốt gần nhất)")
    ap.add_argument("--no-preview", action="store_true", help="không xuất ảnh vẽ nhãn để xem nhanh")
    ap.set_defaults(**{k: v for k, v in profile_args(prof).items() if v is not None})
    a = ap.parse_args(argv)
    a.profile_data = prof
    a.device = pick_device(a.device)
    print(f"[profile] {prof['name']}: detector {a.det_model} ({a.det_type}), embedder {a.emb_model}, "
          f"luật pallet {'bật' if a.legs else 'tắt'}")
    a.out.mkdir(parents=True, exist_ok=True)

    # --- model có sẵn: không đọc ảnh mẫu
    model = load_label_model(a.model) if a.model else None
    if a.model and model is None:
        raise SystemExit(f"Không nạp được model ở {a.model} (thiếu model.json/model.npz hoặc khác phiên bản)")
    use_model = model is not None and not a.seed
    if use_model:  # --- dùng model đã build: không đọc ảnh mẫu
        meta = SeedMeta()
        cls = model.get("classes") or {}
        meta.categories, meta.kp_cat_id = cls.get("categories") or [], cls.get("kp_cat_id")
        meta.kp_names = next((c.get("keypoints", []) for c in meta.categories if c.get("id") == meta.kp_cat_id), [])
        seed_lbl, seed_paths, seeds, seed_kps = [], [], [], None
        if a.max_per_image < 0:
            a.max_per_image = model.get("max_per_image", 1)
        fmt = a.out_format if a.out_format != "auto" else ("coco" if meta.has_kp else "yolo")
        tmpl, cm = model.get("tmpl"), (dict(model["cm"]) if model.get("cm") else None)
        for k in ("det_model", "emb_model", "prompt"):  # vector trong model chỉ so được với đúng model đã build
            if model.get(k) and model[k] != getattr(a, k):
                print(f"[model] dùng {k} = {model[k]} theo model (profile ghi {getattr(a, k)})")
                setattr(a, k, model[k])
        print(f"[model] {a.model}: build {model['built_at']} từ {model['n_images']} ảnh duyệt -> xuất {fmt.upper()}")
    else:
        # --- ảnh mẫu
        meta = SeedMeta()
        seed_lbl, seen = [], set()
        for sd in a.seed:  # gộp nhiều nguồn, ảnh trùng tên gốc chỉ lấy lần đầu (nguồn đứng trước ưu tiên)
            for p, b in load_seed_labels(sd, meta):
                if orig_name(p) not in seen:
                    seen.add(orig_name(p))
                    seed_lbl.append((p, b))
        if len(seed_lbl) < 2:
            raise SystemExit("Cần ít nhất 2 ảnh mẫu có nhãn (COCO .json hoặc YOLO .txt) trong --seed, hoặc --model")
        seed_paths = [p for p, _ in seed_lbl]
        if a.max_per_image < 0:
            a.max_per_image = max(len(b) for _, b in seed_lbl)
        seeds = [(load_rgb(p), boxes) for p, boxes in seed_lbl]
        fmt = a.out_format if a.out_format != "auto" else ("coco" if meta.has_kp else "yolo")
        if fmt == "coco" and not meta.has_kp:
            raise SystemExit("--out-format coco cần ảnh mẫu COCO có keypoints")
        seed_kps = [[meta.kps.get((p, j)) for j in range(len(b))] for p, b in seed_lbl] if meta.has_kp else None
        tmpl = meta.template(seed_lbl) if meta.has_kp else None
        if a.kp_straighten:
            tmpl = regularize_template(tmpl)
        cm = learn_pallet_color([(img, seed_kps[i]) for i, (img, _) in enumerate(seeds)]) \
            if (seed_kps and a.legs) else None
        cm = calibrate_box(seeds, tmpl, cm) if tmpl is not None else None
        if cm and seed_kps:  # vị trí đặt điểm trong chân, học từ ảnh mẫu
            cm["rho"] = learn_leg_rho([(img, dict(bbox=b, kps=k)) for (img, bs), ks in zip(seeds, seed_kps)
                                       for b, k in zip(bs, ks) if k], None)
        if cm:
            print(f"[seed] bù mép box (trái, trên, phải, dưới): {tuple(round(v, 1) for v in cm['off'])} px")
            print(f"[seed] màu pallet (HSV): H {cm['h_lo']:.0f}-{cm['h_hi']:.0f}, S>={cm['s_min']:.0f}, V>={cm['v_min']:.0f}")
        print(f"[seed] {len(seeds)} ảnh mẫu, {sum(len(g) for _, g in seeds)} box, "
              f"keypoints: {meta.kp_names or 'không'} -> xuất {fmt.upper()}")

    # --- ảnh cần đánh nhãn (bỏ chính các ảnh mẫu nếu --images trỏ vào thư mục export)
    tmp = a.out / "_frames"
    tmp.mkdir(exist_ok=True)
    seed_names = {orig_name(p) for p in seed_paths}  # theo tên gốc: ảnh mẫu có thể là bản copy ở thư mục khác
    if use_model:
        seed_names |= set(model.get("names") or [])  # ảnh đã duyệt lúc build model
    pool = [p for p in list_images(a.images) if orig_name(p) not in seed_names]
    pool += extract_videos(a.images, tmp, a.video_every)
    pool = pool[a.skip:]
    if a.limit > 0:
        pool = pool[:a.limit]
    n0 = len(pool)
    if a.dedupe > 0:
        seed_h = [imagehash.phash(Image.open(p)) for p in seed_paths]
        pool = dedupe(pool, a.dedupe, seed_h)
    print(f"[pool] {n0} ảnh -> {len(pool)} sau khi lọc trùng")

    pipe = Pipeline(a, detector, embedder)

    if use_model:
        apply_label_model(pipe, model)
        print("[eval] bỏ qua đo trên ảnh mẫu (đang dùng model đã build)")
    else:
        print("[eval] đo trên ảnh mẫu ...")
        rep = seed_eval(pipe, seeds, a.iou_easy, a.iou_hard, seed_kps, a.kp_straighten, a.legs, a.easy_deg,
                        [orig_name(p) for p in seed_paths])
        (a.out / "seed_eval.txt").write_text(rep, encoding="utf-8")
        print(rep)

    prev = a.out / "preview"
    if not a.no_preview:
        if prev.exists():
            shutil.rmtree(prev)
        prev.mkdir()
    skel = next((c.get("skeleton", []) for c in meta.categories if c.get("id") == meta.kp_cat_id), [])

    if not use_model:
        pipe.build_exemplars(seeds, seed_kps)
    if a.save_model and not use_model:
        save_label_model(pack_label_model(pipe, tmpl, cm, [orig_name(p) for p in seed_paths], len(seeds),
                                          a.max_per_image, classes=dict(categories=meta.categories,
                                                                        kp_cat_id=meta.kp_cat_id)), a.save_model)
        print(f"[model] đã lưu {a.save_model} (lần sau: --model {a.save_model})")
    # item: (path, W, H, boxes, kps_list); ảnh mẫu đi kèm nhãn gốc vào gói easy
    easy_items = [(p, img.shape[1], img.shape[0], g, seed_kps[i] if seed_kps else [None] * len(g))
                  for i, (p, (img, g)) in enumerate(zip(seed_paths, seeds))] if a.seed_in_zip else []
    review_items, rows, results = [], [], []
    for k, p in enumerate(pool, 1):
        img = load_rgb(p)
        H, W = img.shape[:2]
        boxes, info = pipe.run(img)
        thetas = info.get("thetas", [None] * len(boxes))
        if tmpl is not None:
            layouts = [pipe.nearest_layout(e) for e in info.get("embs", [])]
            boxes, kps, modes, quals = keypoints_for(img, boxes, thetas, tmpl, cm, a.easy_deg, layouts,
                                                     raw_boxes=info.get("raw_boxes"))
            info["kp_mode"] = ";".join(modes)
            info["conf"] = confidence(info, modes, a.easy_deg, quals)
            if cm and info["route"] == "easy" and "template" in modes:  # không dò được chân -> cần người xem
                info["route"], info["reason"] = "review", "legs_not_found"
            elif info["route"] == "easy" and any(q and geom_score(q) < 0.5 for q in quals):
                info["route"], info["reason"] = "review", "bad_geometry"
        else:
            kps = [None] * len(boxes)
        results.append([p, W, H, boxes, kps, info])
        if k % 50 == 0:
            print(f"  {k}/{len(pool)}")

    # bám nhãn theo video: ảnh kém tự tin lấy nhãn từ frame tốt gần nhất (ảnh mẫu cũng làm mốc)
    if a.track and tmpl is not None:
        recs, path_of = {}, {}
        for sp, (img, g), sk in zip(seed_paths, seeds, seed_kps or [None] * len(seeds)):
            recs[orig_name(sp)] = dict(status="manual", conf=None, reason="",
                                       anns=[dict(bbox=b, kps=k or []) for b, k in zip(g, sk or [None] * len(g))])
            path_of[orig_name(sp)] = sp
        for p, W, H, boxes, kps, info in results:
            recs[orig_name(p)] = dict(status="auto", conf=info.get("conf", 0.0), reason=info.get("reason", ""),
                                      anns=[dict(bbox=b, kps=k or []) for b, k in zip(boxes, kps)])
            path_of[orig_name(p)] = p
        n_tr = propagate_video(recs, lambda nm: cv2.imread(str(path_of[nm])))
        for res in results:
            r = recs[orig_name(res[0])]
            if r.get("mode") == "track":  # nhãn bám vẫn để người xem lại (luồng review)
                res[3], res[4] = [x["bbox"] for x in r["anns"]], [x["kps"] for x in r["anns"]]
                res[5].update(kp_mode="track", conf=r["conf"], route="review", reason=r["reason"])
        print(f"[track] {n_tr} ảnh lấy nhãn bám theo video")

    for p, W, H, boxes, kps, info in results:
        (easy_items if info["route"] == "easy" else review_items).append((p, W, H, boxes, kps))
        rows.append(dict(image=str(p), upload_name=orig_name(p), **info))
        if not a.no_preview:
            txt = f"{info['route']} {info.get('kp_mode', '')} conf={info.get('conf', '')} {info.get('reason', '')}"
            draw_preview(load_rgb(p), boxes, kps, skel, txt, prev / f"{info['route']}_{Path(orig_name(p)).stem}.jpg")

    fields = ["image", "upload_name", "n", "route", "reason", "kp_mode", "conf", "theta", "sim", "det"]
    with open(a.out / "report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    if fmt == "coco":
        z1 = package_coco(a.out, "roboflow_easy", easy_items, meta)
        z2 = package_coco(a.out, "roboflow_review", review_items, meta)
    else:
        to_yolo = lambda items: [(p, yolo_lines(b, W, H)) for p, W, H, b, _ in items]
        z1 = package(a.out, "roboflow_easy", to_yolo(easy_items), a.class_name)
        z2 = package(a.out, "roboflow_review", to_yolo(review_items), a.class_name)
    shutil.rmtree(tmp, ignore_errors=True)
    n_easy = len(easy_items) - (len(seeds) if a.seed_in_zip else 0)
    rate = 100 * n_easy / len(pool) if pool else 0
    print(f"\n[done] auto-accept {n_easy}/{len(pool)} ảnh ({rate:.0f}%)")
    print(f"  {z1}\n  {z2}\n  {a.out / 'report.csv'}")
    if not a.no_preview:
        print(f"  {prev}/  (ảnh vẽ nhãn để xem nhanh)")
