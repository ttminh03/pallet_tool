"""Chọn thiết bị chạy model: GPU (CUDA) nếu dùng được, không thì CPU.

Thứ tự ưu tiên: tham số --device / hàm pick_device(pref) > biến môi trường AUTOLABEL_DEVICE > "auto".
"auto" không chỉ hỏi torch.cuda.is_available() mà còn thử cấp phát 1 tensor trên GPU: có máy báo CUDA có
nhưng dùng lỗi (vd. laptop sau khi ngủ: "CUDA unknown error") -> tự chuyển CPU và nói rõ lý do.

Kiểm tra môi trường:  autolabel-check   (hoặc python -m autolabel.device)
"""
import os

_CACHE = {}


def cuda_status():
    """-> (dùng_được: bool, mô_tả: str)."""
    if "status" in _CACHE:
        return _CACHE["status"]
    try:
        import torch
    except Exception as e:  # chưa cài torch
        _CACHE["status"] = (False, f"chưa cài torch ({e})")
        return _CACHE["status"]
    if not torch.cuda.is_available():
        built = torch.version.cuda
        why = "torch bản CPU (không kèm CUDA)" if built is None else "không thấy GPU NVIDIA / driver"
        _CACHE["status"] = (False, why)
        return _CACHE["status"]
    try:
        x = torch.zeros(8, device="cuda")
        float((x + 1).sum())
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 2**30
        _CACHE["status"] = (True, f"{name}, {mem:.1f} GB, CUDA {torch.version.cuda}")
    except Exception as e:
        _CACHE["status"] = (False, f"có GPU nhưng dùng lỗi: {type(e).__name__}: {str(e).splitlines()[0]}")
    return _CACHE["status"]


def pick_device(pref=None, verbose=True):
    """pref: 'auto' | 'cuda' | 'cpu' | None (= biến môi trường AUTOLABEL_DEVICE hoặc auto)."""
    pref = (pref or os.environ.get("AUTOLABEL_DEVICE") or "auto").lower()
    key = ("dev", pref)
    if key in _CACHE:
        return _CACHE[key]
    ok, desc = cuda_status()
    if pref == "cpu":
        dev = "cpu"
        msg = "thiết bị: CPU (chọn tay)"
    elif pref == "cuda":
        if not ok:
            raise RuntimeError(f"Yêu cầu --device cuda nhưng GPU không dùng được: {desc}")
        dev, msg = "cuda", f"thiết bị: GPU — {desc}"
    else:
        dev = "cuda" if ok else "cpu"
        msg = f"thiết bị: GPU — {desc}" if ok else f"thiết bị: CPU (GPU không dùng được: {desc}) — sẽ chậm hơn ~15-20 lần"
    if verbose:
        print(f"[autolabel] {msg}")
    _CACHE[key] = dev
    return dev


def main():
    """autolabel-check: in thông tin môi trường để biết máy này chạy GPU hay CPU."""
    import platform
    import sys
    print(f"Python  : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    try:
        import torch
        print(f"torch   : {torch.__version__} (build CUDA: {torch.version.cuda or 'không — bản CPU'})")
    except Exception as e:
        print(f"torch   : CHƯA CÀI ({e})")
    for mod in ("transformers", "cv2", "numpy", "fastapi"):
        try:
            m = __import__(mod)
            print(f"{mod:8s}: {getattr(m, '__version__', '?')}")
        except Exception:
            print(f"{mod:8s}: chưa cài")
    ok, desc = cuda_status()
    print(f"GPU     : {'DÙNG ĐƯỢC — ' if ok else 'KHÔNG — '}{desc}")
    print(f"=> tool sẽ chạy bằng: {pick_device('auto', verbose=False).upper()}")
    if not ok:
        print("   (CPU vẫn chạy được, chậm ~15-20 lần. Có GPU NVIDIA thì cài driver + torch bản CUDA: xem install.py)")


if __name__ == "__main__":
    main()
