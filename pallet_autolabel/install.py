#!/usr/bin/env python3
"""Cài autolabel trên máy mới (Linux / Windows / macOS), tự chọn torch bản GPU (CUDA) hay CPU.

  python3 install.py                 # tự kiểm tra: có GPU NVIDIA + driver -> torch CUDA, không -> torch CPU
  python3 install.py --cpu           # ép bản CPU
  python3 install.py --venv /đường/dẫn/venv
  python3 install.py --download-models          # tải sẵn model của profile pallet (để sau chạy không cần mạng)

Sau khi cài: kích hoạt venv rồi chạy  autolabel-check  /  autolabel-web --data <thư mục dữ liệu>
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TORCH, TORCHVISION = "2.6.0", "0.21.0"
# CUDA tối đa driver hỗ trợ -> bản wheel torch 2.6 phù hợp
WHEELS = [((12, 6), "cu126"), ((12, 4), "cu124"), ((11, 8), "cu118")]


def run(cmd):
    print("$", " ".join(map(str, cmd)))
    subprocess.check_call(list(map(str, cmd)))


def detect_cuda():
    """-> (tag wheel hoặc None, mô tả)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None, "không thấy nvidia-smi (không có GPU NVIDIA hoặc chưa cài driver)"
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=20).stdout
    except Exception as e:
        return None, f"nvidia-smi lỗi: {e}"
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    name = re.search(r"\|\s+\d+\s+(.+?)\s{2,}", out)
    if not m:
        return None, "nvidia-smi không báo CUDA Version (driver lỗi?)"
    ver = (int(m.group(1)), int(m.group(2)))
    for need, tag in WHEELS:
        if ver >= need:
            return tag, f"GPU {name.group(1).strip() if name else ''}, driver hỗ trợ CUDA {ver[0]}.{ver[1]} -> torch {tag}"
    return None, f"driver chỉ hỗ trợ CUDA {ver[0]}.{ver[1]} (< 11.8) -> dùng CPU; cập nhật driver để dùng GPU"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--venv", type=Path, default=HERE / ".venv")
    ap.add_argument("--cpu", action="store_true", help="ép cài torch bản CPU")
    ap.add_argument("--no-venv", action="store_true", help="cài thẳng vào python hiện tại")
    ap.add_argument("--download-models", action="store_true", help="tải sẵn model Hugging Face của profile pallet")
    a = ap.parse_args()
    if sys.version_info < (3, 10):
        sys.exit(f"Cần Python >= 3.10 (đang là {sys.version.split()[0]})")

    if a.no_venv:
        py = Path(sys.executable)
    else:
        if not a.venv.exists():
            run([sys.executable, "-m", "venv", a.venv])
        py = a.venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"])

    tag, why = (None, "chọn --cpu") if a.cpu else detect_cuda()
    print(f"\n==> {why}\n")
    if tag:
        run([py, "-m", "pip", "install", f"torch=={TORCH}", f"torchvision=={TORCHVISION}",
             "--index-url", f"https://download.pytorch.org/whl/{tag}"])
    elif sys.platform.startswith("linux") or os.name == "nt":
        run([py, "-m", "pip", "install", f"torch=={TORCH}", f"torchvision=={TORCHVISION}",
             "--index-url", "https://download.pytorch.org/whl/cpu"])
    else:  # macOS: bản mặc định
        run([py, "-m", "pip", "install", f"torch=={TORCH}", f"torchvision=={TORCHVISION}"])

    run([py, "-m", "pip", "install", "-c", HERE / "constraints.txt", "-e", HERE])
    print()
    run([py, "-m", "autolabel.device"])  # in GPU dùng được hay CPU

    if a.download_models:
        run([py, "-c", "from autolabel.config import load_profile, profile_args; "
             "from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, AutoImageProcessor, AutoModel; "
             "p = profile_args(load_profile('pallet')); "
             "AutoProcessor.from_pretrained(p['det_model']); AutoModelForZeroShotObjectDetection.from_pretrained(p['det_model']); "
             "AutoImageProcessor.from_pretrained(p['emb_model']); AutoModel.from_pretrained(p['emb_model']); print('đã tải model')"])

    act = f"{a.venv}\\Scripts\\activate" if os.name == "nt" else f"source {a.venv}/bin/activate"
    print(f"\nXong. Dùng:\n  {act}\n  autolabel-web --data <thư mục dữ liệu>      # mở http://localhost:8000\n"
          f"  autolabel --images <ảnh> --model <thư mục model> --out <kết quả>\n  autolabel-check")


if __name__ == "__main__":
    main()
