# autolabel — tự động đánh nhãn box + keypoint cho Roboflow

Gán tay vài ảnh → tool đánh nhãn phần còn lại → xếp ảnh kém tự tin lên đầu để duyệt → xuất zip COCO (có keypoint)
upload thẳng lên Roboflow. Có webapp để sửa nhãn. Mọi thành phần đều Apache 2.0 / MIT / BSD (dùng thương mại được,
không dùng Ultralytics/AGPL).

## 1. Cài trên máy mới
Cần: Python ≥ 3.10. GPU NVIDIA (≥ 6 GB VRAM, có driver) thì nhanh (~1 s/ảnh); không có vẫn chạy bằng CPU (~13–20 s/ảnh).

```bash
python3 install.py            # Windows: install.bat
```
Script tự kiểm tra máy: có GPU NVIDIA + driver → cài torch bản CUDA hợp với driver (cu126 / cu124 / cu118);
không có → torch bản CPU. Cài đúng phiên bản đã kiểm tra (`constraints.txt`), rồi in ra máy sẽ chạy GPU hay CPU.

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `--cpu` | ép cài bản CPU |
| `--venv <thư mục>` | nơi tạo môi trường (mặc định `.venv/` cạnh file) |
| `--download-models` | tải sẵn model Hugging Face (~1 GB) để sau chạy không cần mạng |

Kiểm tra lại bất cứ lúc nào: `autolabel-check`. Kiểm tra nhanh toàn bộ tool (không cần GPU, không tải model):
`python tests/smoke_test.py` (cần `pip install httpx`). Trên GitHub, mỗi lần push sẽ tự cài + chạy kiểm tra này
trên **Windows và Linux** (`.github/workflows/test.yml`, tab Actions).
Khi chạy, tool tự chọn GPU nếu dùng được (thử cấp phát thật, không chỉ hỏi driver), không thì CPU và báo lý do.
Ép tay: `--device cpu|cuda` hoặc biến môi trường `AUTOLABEL_DEVICE=cpu`.

Máy không có mạng: chép thêm `~/.cache/huggingface/hub/models--IDEA-Research--grounding-dino-base` và
`models--facebook--dinov2-small` sang cùng chỗ trên máy mới, chạy với `HF_HUB_OFFLINE=1`.

### Windows
```bat
install.bat
.venv\Scripts\activate
autolabel-check
autolabel-web --data D:\du_lieu\webapp_data
```
- Cần Python ≥ 3.10 từ python.org (tick "Add python.exe to PATH" khi cài) và driver NVIDIA (có `nvidia-smi`).
- Mở full công suất GPU trên laptop ASUS: Armoury Crate → chế độ **Turbo/Performance**, Windows Settings →
  Power mode **Best performance**, cắm sạc. (Lệnh `powerprofilesctl` / `nvidia-smi -pm` ở mục 6 là của Linux.)
- Model Hugging Face nằm ở `%USERPROFILE%\.cache\huggingface\hub` (chép sang máy không có mạng).
- Chưa chạy trên máy Windows thật có GPU; GitHub Actions kiểm tra cài đặt + chức năng chính trên Windows (CPU) mỗi lần push.

## 2. Chạy
```bash
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
autolabel-web --data <thư mục dữ liệu>    # mở http://localhost:8000
```
Thư mục dữ liệu (tự tạo nếu chưa có) chứa mọi thứ của 1 bộ: `images/`, `labels.json`, `meta.json`, `model/`,
`exports/`, `trash/`. Chép cả thư mục sang máy khác là làm tiếp được. `--host 0.0.0.0` cho máy khác trong LAN vào
(web **không có đăng nhập** — chỉ dùng trong mạng tin cậy).

Quy trình trên web:
1. **Tải ảnh / video / zip** hoặc **Tải thư mục** (video tách 1/N frame; zip export COCO của Roboflow nhập luôn nhãn).
2. Sửa tay vài ảnh → **Lưu & duyệt** (`S`).
3. **Build model**: học từ ảnh đã duyệt 1 lần, lưu vào `<data>/model/`.
4. **Tự động đánh nhãn**: dùng model (không đọc lại ảnh duyệt); cuối lượt tự **bám theo video**.
5. Tab **Cần duyệt** xếp theo độ tự tin (nút đảo cao↔thấp) → sửa → duyệt → build lại → chạy lại.
6. **Xuất Roboflow** → Roboflow → Upload Data.

Khác: **Bám theo video** (CPU, vài phút) · **Xoá nhãn tự động** (giữ ảnh duyệt) · **Xoá toàn bộ dữ liệu**
(vào `trash/`) · Xoá ảnh / cả video. Phím: kéo vùng trống = box mới, kéo điểm/cạnh/góc, chuột phải điểm = bị che,
lăn chuột = zoom, `Space`+kéo = di ảnh, `A`/`D` = ảnh trước/sau, `Del` = xoá box, `F` = zoom pallet.

Dòng lệnh (không cần web):
```bash
autolabel --images <ảnh/video> --model <data>/model --out <kết quả>          # dùng model đã build
autolabel --images <ảnh> --seed <export COCO> --out <kết quả> --save-model <thư mục>   # học từ ảnh mẫu, lưu model
autolabel --list-profiles
```
Kết quả: `roboflow_easy.zip`, `roboflow_review.zip`, `report.csv` (điểm tự tin, lý do), `preview/`.

## 3. Thay model cho các trường hợp khác — profile
Mỗi trường hợp là 1 file JSON (`autolabel/profiles/`). Chọn bằng `--profile <tên | đường dẫn .json>` cho cả
`autolabel` và `autolabel-web`.

| Profile | Dùng khi |
|---|---|
| `pallet` (mặc định) | pallet nhựa xanh trước càng xe, 6 keypoint chân — đã chỉnh trên dữ liệu thật |
| `pallet-fast` | máy yếu / CPU: Grounding DINO tiny, nhanh hơn ~2 lần |
| `pallet-owlv2` | thử detector OWLv2 (Google) khi Grounding DINO bắt kém ở bối cảnh mới |
| `generic` | mẫu cho vật thể khác: tắt luật riêng của pallet, sửa `prompt` + `classes` |

Tự tạo: chép 1 file, đổi `"extends"` + phần khác:
```json
{ "name": "thung-carton", "extends": "generic",
  "detector": {"model": "IDEA-Research/grounding-dino-base", "prompt": "cardboard box"},
  "classes": {"categories": [{"id": 0, "name": "box", "supercategory": "none"}], "kp_cat_id": null} }
```
- `detector.type`: `grounding-dino` | `owlv2` | `plugin` (`"model": "goi.module:TenLop"` — lớp tự viết, gọi
  `det(pil, thr) -> (boxes, scores)`). `model` là id Hugging Face hoặc thư mục trên máy.
- `embedder.model`: `facebook/dinov2-small|base|large`… (đổi embedder → phải **Build model** lại).
- `legs`: luật riêng cho pallet nhựa (màu, dò chân, mặt trước/mặt hông). Vật thể khác để `false`.
- `classes`: lớp + keypoint xuất COCO, đặt giống project Roboflow. `template`: vị trí keypoint mặc định trong box.
- Model đã build nhớ detector/embedder lúc build; dùng khác embedder sẽ bị báo phải build lại.

## 4. Cấu trúc
```
pallet_autolabel/
├── install.py / install.sh / install.bat   cài đặt, tự chọn CUDA / CPU
├── pyproject.toml, constraints.txt         gói Python + phiên bản đã kiểm tra
├── autolabel/
│   ├── config.py      profile        ├── profiles/*.json
│   ├── device.py      GPU / CPU      ├── models.py     detector + embedder (thay được)
│   ├── dataio.py      COCO/YOLO/ảnh/video/zip     ├── geometry.py   box, NMS, template
│   ├── legs.py        luật pallet    ├── pipeline.py   ghép các bước, điểm tự tin
│   ├── tracking.py    bám video      ├── labelmodel.py model đóng gói
│   ├── cli.py         lệnh autolabel └── web/          lệnh autolabel-web (app.py + static/)
├── pallet_autolabel.py, webapp.py          lệnh cũ, vẫn chạy (gọi sang gói)
└── _ban_cu/                                code trước khi tách gói
```

## 5. Cách đánh nhãn 1 ảnh (tóm tắt)
Grounding DINO tìm ứng viên → DINOv2 so với ảnh đã duyệt (mẫu dương/âm) → tinh chỉnh box → đặt 6 điểm theo thứ tự:
(1) ảnh duyệt rất giống → mượn box + điểm; (2) dò chân theo màu (mặt trước = phần sáng, bỏ mặt hông phía hướng
về giữa ảnh); (3) mượn ảnh duyệt giống vừa; (4) template. Điểm tự tin = 50% giống mẫu + 20% detector + 20% dò được
chân + 10% độ thẳng, nhân điểm hình học (box cụt, chân lệch). Ảnh kém tự tin lấy nhãn bám theo frame tốt gần nhất
trong video (optical flow trên pallet, nắn vào chân).

## 6. Sự cố hay gặp
- `CUDA unknown error` sau khi laptop ngủ: `sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm` hoặc khởi động lại.
  Tool tự chuyển CPU nếu GPU lỗi và báo lý do.
- Chậm (~5 s/ảnh) dù có GPU: máy ở chế độ tiết kiệm điện / quá nóng → `powerprofilesctl set performance`,
  `sudo nvidia-smi -pm 1`, cắm sạc.
- Thiếu bộ nhớ GPU: đừng chạy CLI cùng lúc web đang tự động đánh nhãn trên card 6 GB.
