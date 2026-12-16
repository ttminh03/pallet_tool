"""Model đóng gói: học từ ảnh đã duyệt 1 lần, lưu (model.json + model.npz), nạp lại không cần đọc ảnh duyệt."""
import json
import time
from pathlib import Path

import numpy as np

from .legs import calibrate_box, learn_leg_rho, learn_pallet_color


MODEL_VERSION = 1


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def pack_label_model(pipe, tmpl, cm, names, n_images, max_per_image, fingerprint="", classes=None):
    """Gói kết quả đã học (pipe đã build_exemplars) thành dict model."""
    a = pipe.a
    return dict(version=MODEL_VERSION, built_at=time.strftime("%Y-%m-%d %H:%M:%S"), n_images=n_images,
                names=list(names or []), fingerprint=fingerprint, classes=classes,
                tmpl=None if tmpl is None else np.asarray(tmpl, float), cm=cm, max_per_image=max_per_image,
                det_model=getattr(a, "det_model", ""), emb_model=getattr(a, "emb_model", ""),
                det_type=getattr(a, "det_type", "auto"), prompt=getattr(a, "prompt", ""),
                pos=pipe.pos, neg=pipe.neg, lay=pipe.lay, lay_emb=pipe.lay_emb)


def build_label_model(pipe, seeds, seed_kps, tmpl, names=None, fingerprint="", classes=None, progress=None):
    """Học mọi thứ cần cho tự động đánh nhãn từ ảnh đã duyệt, gói vào 1 dict:
    mẫu dương/âm + bố cục mượn (DINOv2, cần chạy detector trên từng ảnh duyệt -> phần tốn thời gian),
    màu pallet, độ lệch box, vị trí điểm trong chân, template. seeds: list[(img_rgb, boxes)].
    classes: {categories, kp_cat_id} để xuất COCO đúng lớp khi chỉ có model."""
    cm = None
    if tmpl is not None and len(tmpl):
        cm = learn_pallet_color([(img, k) for (img, _), k in zip(seeds, seed_kps or [None] * len(seeds))])
        cm = calibrate_box(seeds, tmpl, cm)
        if cm and seed_kps:
            cm["rho"] = learn_leg_rho([(img, dict(bbox=b, kps=k)) for (img, bs), ks in zip(seeds, seed_kps)
                                       for b, k in zip(bs, ks) if k], None)
    pipe.build_exemplars(seeds, seed_kps, progress)
    return pack_label_model(pipe, tmpl, cm, names, len(seeds),
                            max(len(b) for _, b in seeds) if seeds else 1, fingerprint, classes)


def save_label_model(model, out_dir):
    """Lưu model: out_dir/model.json (thông số) + out_dir/model.npz (vector đặc trưng)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray(model[k], np.float32) for k in ("pos", "neg", "lay_emb")}
    np.savez_compressed(out_dir / "model.npz", **arrays)
    meta = {k: v for k, v in model.items() if k not in arrays}
    tmp = out_dir / "model.json.tmp"
    tmp.write_text(json.dumps(_jsonable(meta), ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out_dir / "model.json")


def load_label_model(out_dir):
    """Nạp model đã build; None nếu chưa có hoặc khác phiên bản."""
    out_dir = Path(out_dir)
    if not (out_dir / "model.json").exists() or not (out_dir / "model.npz").exists():
        return None
    m = json.loads((out_dir / "model.json").read_text(encoding="utf-8"))
    if m.get("version") != MODEL_VERSION:
        return None
    z = np.load(out_dir / "model.npz")
    m.update({k: z[k] for k in z.files})
    if m.get("tmpl") is not None:
        m["tmpl"] = np.asarray(m["tmpl"], float)
    if m.get("cm") and m["cm"].get("off") is not None:
        m["cm"]["off"] = tuple(m["cm"]["off"])
    return m


def apply_label_model(pipe, model):
    """Gắn model vào pipeline (không đọc ảnh duyệt). Trả về (tmpl, cm)."""
    pipe.pos, pipe.neg = model["pos"], model["neg"]
    pipe.lay, pipe.lay_emb = model["lay"], model["lay_emb"]
    pipe.a.max_per_image = model.get("max_per_image", 1)
    return model.get("tmpl"), (dict(model["cm"]) if model.get("cm") else None)
