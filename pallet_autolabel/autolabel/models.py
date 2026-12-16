"""Model nơ-ron dùng để đánh nhãn — THAY ĐƯỢC qua profile (xem config.py, profiles/*.json):

  detector  : tìm vật thể theo câu chữ (zero-shot), trả về box + điểm.
      type "grounding-dino"  IDEA-Research/grounding-dino-base | grounding-dino-tiny   (Apache 2.0)
      type "owlv2"           google/owlv2-base-patch16-ensemble | owlv2-large-...      (Apache 2.0)
      type "auto"            đoán theo tên model
      type "plugin"          model = "goi.module:TenLop" — lớp tự viết, gọi det(pil, thr) -> (boxes_xyxy, scores)
  embedder  : vector đặc trưng để so ảnh mới với ảnh đã duyệt (mọi model ảnh HF có pooler_output hoặc CLS)
      vd. facebook/dinov2-small | dinov2-base | dinov2-large  (Apache 2.0)

Model / checkpoint là id Hugging Face (tự tải lần đầu) hoặc đường dẫn thư mục trên máy (chạy không cần mạng).
Không dùng Ultralytics YOLO (AGPL-3.0).
"""
import importlib

import numpy as np
from PIL import Image

from .device import pick_device


def _guess_kind(model_id: str) -> str:
    m = model_id.lower()
    if "owl" in m:
        return "owlv2"
    return "grounding-dino"


class Detector:
    """Detector zero-shot qua HF transformers (Grounding DINO hoặc OWLv2)."""

    def __init__(self, model_id: str, prompt: str, kind: str = "auto", device: str = None):
        self.kind = _guess_kind(model_id) if kind in (None, "", "auto") else kind
        self.dev = pick_device(device)
        self.model_id = model_id
        p = prompt.lower().strip()
        if self.kind == "grounding-dino":
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            self.proc = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.dev).eval()
            self.prompt = p if p.endswith(".") else p + "."  # Grounding DINO cần dấu chấm cuối câu
        elif self.kind in ("owlv2", "owlvit"):
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            self.proc = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.dev).eval()
            self.prompt = [[q.strip() for q in p.rstrip(".").split(".") if q.strip()]]  # "a. b" -> ["a", "b"]
        else:
            raise ValueError(f"detector type không hỗ trợ: {self.kind} (grounding-dino | owlv2 | plugin)")

    def __call__(self, pil: Image.Image, thr: float):
        import torch
        with torch.no_grad():
            inp = self.proc(images=pil, text=self.prompt, return_tensors="pt").to(self.dev)
            out = self.model(**inp)
            if self.kind == "grounding-dino":
                kw = dict(text_threshold=thr, target_sizes=[pil.size[::-1]])
                try:  # transformers mới
                    r = self.proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=thr, **kw)[0]
                except TypeError:  # transformers cũ
                    r = self.proc.post_process_grounded_object_detection(out, inp.input_ids, box_threshold=thr, **kw)[0]
            else:
                ts = torch.tensor([pil.size[::-1]], device=self.dev)
                try:
                    r = self.proc.post_process_grounded_object_detection(out, threshold=thr, target_sizes=ts)[0]
                except (AttributeError, TypeError):
                    r = self.proc.post_process_object_detection(out, threshold=thr, target_sizes=ts)[0]
        return r["boxes"].cpu().numpy().tolist(), r["scores"].cpu().numpy().tolist()


class Embedder:
    """Vector đặc trưng (chuẩn hoá L2) của các crop. Mặc định DINOv2."""

    def __init__(self, model_id: str, device: str = None):
        from transformers import AutoImageProcessor, AutoModel
        self.dev = pick_device(device)
        self.model_id = model_id
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.dev).eval()

    batch = 32  # số crop mỗi lần đưa vào model; tự giảm khi thiếu bộ nhớ GPU

    def _embed(self, crops, dev):
        import torch
        with torch.no_grad():
            inp = self.proc(images=crops, return_tensors="pt").to(dev)
            o = self.model(**inp)
            e = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
            return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()

    def __call__(self, crops: list[Image.Image]) -> np.ndarray:
        """Chạy theo lô (build model với vài trăm ảnh duyệt có thể ra >1000 crop: 1 lô duy nhất làm tràn GPU 6 GB).
        Thiếu bộ nhớ -> giảm nửa lô và thử lại; lô 1 vẫn thiếu -> chạy lô đó bằng CPU."""
        import torch
        if not crops:
            return np.zeros((0, 1), np.float32)
        out, i = [], 0
        while i < len(crops):
            chunk = crops[i:i + self.batch]
            try:
                out.append(self._embed(chunk, self.dev))
                i += len(chunk)
            except torch.OutOfMemoryError:
                if self.dev == "cuda":
                    torch.cuda.empty_cache()
                if self.batch > 1:
                    self.batch = max(1, self.batch // 2)
                    print(f"[autolabel] thiếu bộ nhớ GPU khi embed -> giảm lô còn {self.batch}")
                else:  # lô 1 vẫn thiếu: lô này chạy CPU
                    self.model.to("cpu")
                    out.append(self._embed(chunk, "cpu"))
                    self.model.to(self.dev)
                    i += len(chunk)
        return np.concatenate(out, 0)


def make_detector(model_id: str, prompt: str, kind: str = "auto", device: str = None):
    """Tạo detector theo profile. kind="plugin": model_id = "goi.module:TenLop", lớp nhận (prompt, device)."""
    if kind == "plugin":
        mod, cls = model_id.split(":")
        return getattr(importlib.import_module(mod), cls)(prompt=prompt, device=pick_device(device))
    return Detector(model_id, prompt, kind, device)


def make_embedder(model_id: str, device: str = None):
    return Embedder(model_id, device)


class _Cached:
    """Nhớ kết quả detector theo (nội dung ảnh, ngưỡng): leave-one-out gọi lại cùng ảnh mẫu rất nhiều lần
    (n ảnh mẫu -> ~n^2 lượt), có cache thì mỗi ảnh chỉ chạy 1 lần."""

    def __init__(self, det):
        self.det, self.mem = det, {}

    def __call__(self, pil, thr):
        import hashlib
        key = (hashlib.md5(pil.tobytes()).hexdigest(), pil.size, thr)
        if key not in self.mem:
            self.mem[key] = self.det(pil, thr)
        b, s = self.mem[key]
        return [list(x) for x in b], list(s)
