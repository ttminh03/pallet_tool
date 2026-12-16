"""Đọc / ghi dữ liệu: nhãn COCO/YOLO, ảnh, video, lọc trùng, đóng gói zip Roboflow, ảnh xem nhanh."""
import json
import re
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import imagehash


IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def find_label(img: Path) -> Path | None:
    """Tìm file nhãn YOLO: cùng thư mục, hoặc .../images/ -> .../labels/."""
    cands = [img.with_suffix(".txt")]
    parts = list(img.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        parts[i] = "labels"
        cands.append(Path(*parts).with_suffix(".txt"))
    return next((c for c in cands if c.exists()), None)


def read_yolo(txt: Path, W: int, H: int) -> list[list[float]]:
    boxes = []
    for line in txt.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cx, cy, w, h = map(float, p[1:5])
        boxes.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    return boxes  # xyxy, pixel


def yolo_lines(boxes, W, H, cls=0) -> str:
    out = []
    for x1, y1, x2, y2 in boxes:
        out.append(f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                   f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    return "\n".join(out)


class SeedMeta:
    """Thông tin keypoint lấy từ file COCO mẫu (Roboflow Keypoint Detection)."""

    def __init__(self):
        self.categories = []     # giữ nguyên categories gốc để Roboflow nhận đúng lớp/điểm
        self.kp_cat_id = None    # category có keypoints
        self.kp_names = []
        self.kps = {}            # (path, idx_box) -> [[x, y, v]*K]

    @property
    def has_kp(self):
        return self.kp_cat_id is not None and bool(self.kp_names)

    def template(self, seed_lbl):
        """Vị trí trung bình của từng keypoint, chuẩn hoá theo bbox: (u, v) với 0..1 = mép box."""
        uv = []
        for p, boxes in seed_lbl:
            for j, (x1, y1, x2, y2) in enumerate(boxes):
                k = self.kps.get((p, j))
                if not k or x2 <= x1 or y2 <= y1:
                    continue
                uv.append([[(x - x1) / (x2 - x1), (y - y1) / (y2 - y1)] for x, y, _ in k])
        return np.mean(np.array(uv), axis=0) if uv else None


def load_seed_labels(seed_dir: Path, meta: "SeedMeta | None" = None) -> list[tuple[Path, list]]:
    """Đọc ảnh mẫu. Hỗ trợ:
    - COCO (Roboflow export: */_annotations.coco.json, ảnh nằm cùng thư mục), kể cả keypoints
    - YOLO (file .txt cùng tên, hoặc images/ -> labels/)
    Trả về list[(đường_dẫn_ảnh, box_xyxy_pixel)]. Keypoint (nếu có) ghi vào `meta`."""
    out = []
    for js in sorted(seed_dir.rglob("*.json")):
        try:
            d = json.loads(js.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not {"images", "annotations"} <= d.keys():
            continue
        kp_cat = next((c for c in d.get("categories", []) if c.get("keypoints")), None)
        if meta is not None and kp_cat and meta.kp_cat_id is None:
            meta.categories = d["categories"]
            meta.kp_cat_id = kp_cat["id"]
            meta.kp_names = list(kp_cat["keypoints"])
        anns = {}
        for a in d["annotations"]:
            x, y, w, h = a["bbox"]
            anns.setdefault(a["image_id"], []).append(([x, y, x + w, y + h], a.get("keypoints")))
        for im in d["images"]:
            p = js.parent / im["file_name"]
            if p.exists() and im["id"] in anns:   # bỏ ảnh không có box
                boxes = []
                for j, (b, k) in enumerate(anns[im["id"]]):
                    boxes.append(b)
                    if meta is not None and k and meta.kp_names and len(k) == 3 * len(meta.kp_names):
                        meta.kps[(p, j)] = [k[i:i + 3] for i in range(0, len(k), 3)]
                out.append((p, boxes))
    if out:
        return out
    for p in list_images(seed_dir):  # fallback YOLO
        lbl = find_label(p)
        if lbl:
            W, H = Image.open(p).size
            out.append((p, read_yolo(lbl, W, H)))
    return out


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)


def extract_videos(root: Path, tmp: Path, every: int) -> list[Path]:
    """Tách frame từ video (mỗi `every` frame lấy 1)."""
    out = []
    for v in sorted(p for p in root.rglob("*") if p.suffix.lower() in VID_EXT):
        cap, i = cv2.VideoCapture(str(v)), 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % every == 0:
                f = tmp / f"{v.stem}_{i:06d}.jpg"
                cv2.imwrite(str(f), fr)
                out.append(f)
            i += 1
        cap.release()
    return out


def dedupe(paths, max_dist, ref_hashes=(), window=50):
    """Bỏ frame gần trùng (pHash). So với `window` ảnh giữ gần nhất + toàn bộ ảnh mẫu."""
    kept, recent = [], []
    ref = list(ref_hashes)
    for p in paths:
        h = imagehash.phash(Image.open(p))
        if any(h - r <= max_dist for r in ref) or any(h - r <= max_dist for r in recent[-window:]):
            continue
        kept.append(p)
        recent.append(h)
    return kept


def package(out_dir: Path, name: str, items, class_name: str) -> Path:
    """items: list[(img_path, yolo_text)]. Tạo zip định dạng YOLO cho Roboflow."""
    root = out_dir / name
    if root.exists():
        shutil.rmtree(root)
    (root / "train/images").mkdir(parents=True)
    (root / "train/labels").mkdir(parents=True)
    used = set()
    for src, txt in items:
        stem = src.stem
        while stem in used:  # tránh trùng tên khi ảnh đến từ nhiều thư mục con
            stem += "_"
        used.add(stem)
        shutil.copy2(src, root / "train/images" / f"{stem}{src.suffix.lower()}")
        (root / "train/labels" / f"{stem}.txt").write_text(txt, encoding="utf-8")  # rỗng = ảnh không có pallet / chưa có box
    (root / "data.yaml").write_text(f"train: train/images\nnc: 1\nnames: ['{class_name}']\n", encoding="utf-8")
    zpath = out_dir / f"{name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in root.rglob("*"):
            z.write(f, f.relative_to(root))
    shutil.rmtree(root)
    return zpath


def orig_name(p: Path) -> str:
    """Bỏ hậu tố Roboflow: video_color_000001_png.rf.XXXX.png -> video_color_000001.png"""
    m = re.match(r"^(.*)_(png|jpe?g|bmp|webp)\.rf\.[^.]+\.\w+$", p.name, re.I)
    return f"{m.group(1)}.{m.group(2).lower()}" if m else p.name


def package_coco(out_dir: Path, name: str, items, meta: SeedMeta) -> Path:
    """items: list[(img_path, W, H, boxes, kps_list)]. Tạo zip COCO (có keypoints) cho Roboflow:
    train/_annotations.coco.json + ảnh cùng thư mục — đúng cấu trúc Roboflow tự export."""
    root = out_dir / name
    if root.exists():
        shutil.rmtree(root)
    (root / "train").mkdir(parents=True)
    images, anns, used = [], [], set()
    K = len(meta.kp_names)
    for img_id, (src, W, H, boxes, kps_list) in enumerate(items):
        fn = orig_name(src)
        while fn in used:
            fn = Path(fn).stem + "_" + Path(fn).suffix
        used.add(fn)
        shutil.copy2(src, root / "train" / fn)
        images.append(dict(id=img_id, file_name=fn, width=W, height=H))
        for b, kp in zip(boxes, kps_list):
            x1, y1, x2, y2 = b
            a = dict(id=len(anns) + 1, image_id=img_id, category_id=meta.kp_cat_id,
                     bbox=[round(float(x1), 2), round(float(y1), 2), round(float(x2 - x1), 2), round(float(y2 - y1), 2)],
                     area=round(float((x2 - x1) * (y2 - y1)), 2), iscrowd=0, segmentation=[])
            if kp and len(kp) == K:
                a["keypoints"] = [round(float(v), 3) if i % 3 < 2 else int(v) for i, v in enumerate(np.ravel(kp))]
                a["num_keypoints"] = sum(1 for p in kp if p[2] > 0)
            anns.append(a)
    d = dict(info=dict(description="pallet_autolabel"), licenses=[], categories=meta.categories,
             images=images, annotations=anns)
    (root / "train/_annotations.coco.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    zpath = out_dir / f"{name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in root.rglob("*"):
            z.write(f, f.relative_to(root))
    shutil.rmtree(root)
    return zpath


def draw_preview(img_rgb, boxes, kps_list, skeleton, text, path: Path):
    """Ảnh xem nhanh: box xanh lá, keypoint đỏ (đánh số), skeleton vàng."""
    im = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    for b, kp in zip(boxes, kps_list):
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 1)
        if kp:
            for i, j in skeleton:  # COCO skeleton đánh số từ 1
                p, q = kp[i - 1], kp[j - 1]
                cv2.line(im, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), (0, 220, 255), 1)
            for n, (x, y, _) in enumerate(kp):
                cv2.circle(im, (int(x), int(y)), 4, (0, 0, 255), -1)
                cv2.putText(im, str(n), (int(x) + 5, int(y) - 5), 0, 0.5, (0, 0, 255), 1)
    cv2.putText(im, text, (10, 30), 0, 0.8, (0, 255, 255), 2)
    cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 85])


def load_rgb(p: Path) -> np.ndarray:
    return np.array(Image.open(p).convert("RGB"))
