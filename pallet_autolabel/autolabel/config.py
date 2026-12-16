"""Profile cấu hình: mỗi trường hợp đánh nhãn (pallet, pallet máy yếu, vật thể khác...) là 1 file JSON.

Có sẵn trong autolabel/profiles/:  pallet (mặc định) · pallet-fast · pallet-owlv2 · generic
Tự tạo: chép 1 file, sửa, rồi dùng  --profile duong/dan/profile_cua_toi.json
  "extends": "pallet"   kế thừa profile khác, chỉ ghi phần khác
  detector.type/model/prompt/det_thr   model tìm vật thể (xem models.py)
  embedder.model                        model so ảnh với ảnh đã duyệt
  thresholds                            ngưỡng giống mẫu / luồng dễ / tinh chỉnh box
  legs                                  bật luật riêng cho pallet (màu, dò chân, mặt trước/mặt hông)
  track                                 bám nhãn theo video
  classes                               lớp + keypoint xuất COCO (theo project Roboflow)
  template                              vị trí keypoint mặc định trong box (khi chưa có ảnh duyệt)
"""
import json
from pathlib import Path

PROFILE_DIR = Path(__file__).parent / "profiles"
DEFAULT_PROFILE = "pallet"


def list_profiles():
    """-> list[(tên, mô tả)] các profile có sẵn."""
    out = []
    for f in sorted(PROFILE_DIR.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        out.append((f.stem, d.get("description", "")))
    return out


def _merge(base, over):
    r = dict(base)
    for k, v in over.items():
        r[k] = _merge(r[k], v) if isinstance(v, dict) and isinstance(r.get(k), dict) else v
    return r


def load_profile(name_or_path=None, _depth=0):
    """Tên profile có sẵn hoặc đường dẫn file .json. Trả về dict đã gộp 'extends'."""
    name_or_path = name_or_path or DEFAULT_PROFILE
    p = Path(name_or_path)
    if p.suffix != ".json" or not p.exists():
        p = PROFILE_DIR / f"{name_or_path}.json"
    if not p.exists():
        have = ", ".join(n for n, _ in list_profiles())
        raise SystemExit(f"Không thấy profile '{name_or_path}'. Có sẵn: {have} (hoặc đưa đường dẫn file .json)")
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("extends") and _depth < 5:
        d = _merge(load_profile(d["extends"], _depth + 1), {k: v for k, v in d.items() if k != "extends"})
    d.setdefault("name", p.stem)
    return d


def profile_args(prof):
    """Profile -> các tham số phẳng dùng cho pipeline / argparse (tên giống CLI)."""
    det, emb, th = prof.get("detector", {}), prof.get("embedder", {}), prof.get("thresholds", {})
    return dict(
        det_type=det.get("type", "auto"), det_model=det.get("model"), prompt=det.get("prompt"),
        det_thr=det.get("det_thr", 0.2), emb_model=emb.get("model"),
        sim_thr=th.get("sim_thr", 0.55), easy_sim=th.get("easy_sim", 0.70), easy_det=th.get("easy_det", 0.35),
        easy_deg=th.get("easy_deg", 5.0), refine_pad=th.get("refine_pad", 0.08),
        legs=bool(prof.get("legs", True)), track=bool(prof.get("track", True)),
    )


def main():
    """autolabel-profiles: liệt kê profile có sẵn."""
    for n, d in list_profiles():
        print(f"{n:14s} {d}")


if __name__ == "__main__":
    main()
