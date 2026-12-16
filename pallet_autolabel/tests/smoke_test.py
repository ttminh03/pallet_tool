"""Kiểm tra nhanh sau khi cài (không cần GPU, không tải model): python tests/smoke_test.py
Chạy được trên Windows / Linux / macOS; GitHub Actions chạy file này trên cả Windows và Linux."""
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

ok = 0


def check(name, cond, extra=""):
    global ok
    print(("  OK  " if cond else "  LỖI ") + name + (f" — {extra}" if extra else ""))
    if not cond:
        sys.exit(1)
    ok += 1


def main():
    import autolabel
    from autolabel.config import list_profiles, load_profile, profile_args
    from autolabel.dataio import SeedMeta, orig_name, package_coco
    from autolabel.device import cuda_status, pick_device
    from autolabel.labelmodel import load_label_model
    import autolabel.cli  # noqa: F401
    import autolabel.web.app as app

    print(f"autolabel {autolabel.__version__}, Python {sys.version.split()[0]}, {sys.platform}")
    check("profile có sẵn", {n for n, _ in list_profiles()} >= {"pallet", "pallet-fast", "generic"})
    p = profile_args(load_profile("pallet-fast"))
    check("profile kế thừa (pallet-fast)", p["det_model"].endswith("tiny") and p["emb_model"])
    dev = pick_device("auto", verbose=False)
    check("chọn thiết bị", dev in ("cuda", "cpu"), f"{dev} ({cuda_status()[1]})")
    check("bỏ hậu tố Roboflow", orig_name(Path("video_color_000001_png.rf.abc123.png")) == "video_color_000001.png")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # ảnh + zip COCO có tên tiếng Việt (bảng mã UTF-8 trên Windows)
        img = np.full((120, 200, 3), 90, np.uint8)
        cv2.imwrite(str(td / "ảnh_thử_000001.png"), img)
        meta = SeedMeta()
        meta.categories = [{"id": 1, "name": "pallét_thử", "keypoints": ["p0", "p1"], "skeleton": [[1, 2]]}]
        meta.kp_cat_id, meta.kp_names = 1, ["p0", "p1"]
        z = package_coco(td, "goi_thu", [(td / "ảnh_thử_000001.png", 200, 120, [[10, 20, 100, 80]],
                                          [[[20, 30, 2], [20, 70, 2]]])], meta)
        d = json.loads(zipfile.ZipFile(z).read("train/_annotations.coco.json").decode("utf-8"))
        check("đóng zip COCO (UTF-8)", d["categories"][0]["name"] == "pallét_thử" and len(d["annotations"]) == 1)

        # webapp: tách video (file tạm phải đóng trước khi đọc — lỗi kinh điển trên Windows)
        vid = td / "xe nâng.avi"
        vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for i in range(12):
            vw.write(np.full((48, 64, 3), i * 20, np.uint8))
        vw.release()
        st = app.Store(td / "data")
        n = app.add_video(st, vid.name, vid.read_bytes(), 5)
        check("tách video thành ảnh", n == 3, f"{n} ảnh: {sorted(st.labels)}")
        st.save()
        check("lưu nhãn", json.loads((td / "data" / "labels.json").read_text(encoding="utf-8")) == st.labels)
        check("chưa có model -> None", load_label_model(td / "data" / "model") is None)

        # API web chạy được (không nạp model nơ-ron)
        from fastapi.testclient import TestClient
        from types import SimpleNamespace
        c = TestClient(app.create_app(td / "data", SimpleNamespace(**profile_args(load_profile()), device=dev)))
        check("trang web", c.get("/").status_code == 200)
        check("API danh sách ảnh", len(c.get("/api/images").json()) == 3)
        r = c.post("/api/delete", json={"names": [sorted(st.labels)[0]]}).json()
        check("xoá ảnh vào thùng rác", r["deleted"] == 1)
    print(f"\nTất cả {ok} kiểm tra đều qua.")


if __name__ == "__main__":
    main()
