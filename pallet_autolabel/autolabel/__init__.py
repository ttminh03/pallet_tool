"""autolabel — tự động đánh nhãn ảnh (box + keypoint) để upload Roboflow, kèm webapp sửa nhãn.

Module:
  config      profile cấu hình (chọn model, ngưỡng, bật/tắt luật pallet) — autolabel/profiles/*.json
  device      chọn GPU (CUDA) / CPU tự động; lệnh kiểm tra: autolabel-check
  models      detector (Grounding DINO / OWLv2 / plugin) + embedder (DINOv2...) — thay qua profile
  dataio      đọc/ghi COCO, YOLO, ảnh, video, đóng zip Roboflow
  geometry    IoU, NMS, tinh chỉnh box, template keypoint
  legs        luật riêng cho pallet (màu, chân, mặt trước/mặt hông)
  pipeline    ghép các bước, điểm tự tin, đánh giá
  tracking    bám nhãn theo video (CPU)
  labelmodel  model đóng gói: build 1 lần từ ảnh duyệt, dùng nhiều lần
  cli         lệnh autolabel
  web         lệnh autolabel-web
"""
import os as _os

# Cấp phát bộ nhớ GPU chống phân mảnh (gợi ý của chính PyTorch khi báo thiếu bộ nhớ); phải đặt trước khi dùng CUDA
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Windows: console / file log mặc định bảng mã cp1252 -> in tiếng Việt bị lỗi; ép UTF-8
if _os.name == "nt":
    import sys as _sys
    for _s in (_sys.stdout, _sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

__version__ = "0.2.2"
