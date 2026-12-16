# BÀN GIAO: Pallet auto-label tool (cho agent chạy local)

> Đọc hết file này trước khi làm. Trả lời người dùng (Minh) bằng **tiếng Việt**, ngắn gọn, có ví dụ.
> Minh là kỹ sư automation/robotics, dùng Linux. Đừng làm phức tạp quá mức cần thiết.

## 1. Mục tiêu
Tool tự động đánh nhãn ảnh **pallet trước càng xe nâng** để **giảm thời gian gán nhãn** trên Roboflow.
- Mỗi gói data: Minh gán tay 5–10 ảnh mẫu → tool gán phần còn lại → xuất gói upload lại Roboflow.
- Chỉ tiêu chính xác (đúng = IoU với box người gán):
  - Ảnh **dễ** (pallet thẳng / nghiêng trong ±5°): **> 90%**, IoU ≥ 0.8
  - Ảnh còn lại: **~70%**, IoU ≥ 0.7
- Ver hiện tại: **script CLI độc lập**, chưa làm webapp. Webapp (FastAPI + Celery) chỉ làm khi script đạt chỉ tiêu.

## 2. Ràng buộc BẮT BUỘC
- **Chỉ dùng thành phần free, dùng thương mại được** (Apache 2.0 / MIT / BSD).
- **KHÔNG dùng Ultralytics YOLO** (v5/v8/11/26, YOLO-World bản Ultralytics): AGPL-3.0, cả model tự train cũng dính.
  Khi cần detector riêng: **RF-DETR size N/S/M/L** (Apache 2.0). Tránh size Atto/Femto/Pico/XL/2XL (license riêng của Roboflow).
- **KHÔNG dùng MinIO** (community edition đã ngừng). Lưu file trên filesystem; sau này nếu cần thì SeaweedFS/Garage.
- Redis → dùng **Valkey** nếu làm queue.

## 3. Dữ liệu trên máy
- Thư mục làm việc: `/home/minh/congty/pallet` (**chưa xem nội dung, hãy `ls`/`find` trước**).
- Ảnh tách từ video camera (tên kiểu `video_color_000007.png`, có thể có kèm stream depth).
- Roboflow: workspace `tic-jfm4q`, project `pallet-dyfii`.
  Job `images_png` có 504 ảnh: **5 ảnh đã gán, 499 chưa gán**.
- Roboflow của Minh **chỉ export được COCO** (job → ⋮ → Download).

## 4. ⚠️ VẤN ĐỀ MỞ: làm trước tiên
Project Roboflow hiển thị loại **Keypoint Detection**. Ảnh chụp màn hình nhãn cho thấy **6 điểm** trên đế pallet
(nghi là 3 điểm cạnh trên + 3 điểm cạnh dưới), không chắc là bbox thường.

**Tool hiện tại chỉ xuất bbox (YOLO).** Việc cần làm:
1. Mở file `_annotations.coco.json` trong bản export, kiểm tra:
   - `categories[*].keypoints` và `skeleton` có không? Thứ tự và tên 6 điểm?
   - `annotations[*].keypoints` (dạng `[x,y,v]*6`) có giá trị không?
2. Báo Minh kết quả, chốt hướng:
   - **Chỉ cần bbox**: giữ nguyên tool, Minh tạo project Object Detection để upload.
   - **Cần keypoint**: mở rộng tool (xem mục 7, bước 2).

## 5. Trạng thái code hiện tại
```
pallet_autolabel/
  pallet_autolabel.py   # toàn bộ pipeline
  requirements.txt      # torch, transformers, opencv-python-headless, imagehash, pillow, numpy
  README.md             # hướng dẫn chạy cho người dùng
  HANDOFF.md            # file này
```
Pipeline trong `pallet_autolabel.py`:
1. `load_seed_labels()`: đọc ảnh mẫu, **COCO** (`*.json`, ảnh cùng thư mục) hoặc YOLO (fallback). Bỏ ảnh không có box.
2. `extract_videos()` + `dedupe()`: tách frame video, lọc trùng bằng pHash (so với cả ảnh mẫu).
3. `Detector`: **Grounding DINO** (`IDEA-Research/grounding-dino-base`, HF transformers), prompt `"pallet"`, ngưỡng thấp 0.2.
4. `Embedder` + `Pipeline.build_exemplars()`: **DINOv2** (`facebook/dinov2-small`). Box GT của ảnh mẫu là mẫu dương;
   box ứng viên lệch GT (IoU<0.3) trong ảnh mẫu là **mẫu âm** (để loại lỗi box nguyên kiện hàng). Crop được pad vuông
   trước khi embed vì pallet rất dẹt.
5. `refine()`: xử lý ảnh cổ điển: snap 4 cạnh bằng Sobel profile trong ±15% quanh cạnh cũ, đo góc θ bằng Hough (trung vị).
   Giới hạn thay đổi kích thước 35%, vượt quá thì giữ box cũ.
6. Phân luồng: **easy** khi |θ| ≤ 5°, sim ≥ 0.70, det ≥ 0.35 và không phải box "ép chọn"; còn lại vào **review**.
7. `seed_eval()`: leave-one-out trên ảnh mẫu, ghi `seed_eval.txt`.
8. `package()`: xuất `roboflow_easy.zip` (gồm cả ảnh mẫu) và `roboflow_review.zip`, định dạng YOLO
   (`data.yaml`, `train/images`, `train/labels`), kèm `report.csv`.

**Đã test:** chỉ với **detector/embedder giả** trên ảnh giả lập (snap cạnh IoU 0.81 → 0.98, góc đúng ±0.1°,
phân luồng đúng, đọc COCO khớp YOLO, zip đúng cấu trúc).
**CHƯA test:** model thật (Grounding DINO / DINOv2) và ảnh thật. Có thể phát sinh lỗi API giữa các bản transformers
(đã có fallback `threshold` / `box_threshold` trong `Detector.__call__`).

## 6. Chạy
```bash
cd pallet_autolabel
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # chỉnh theo nvidia-smi
pip install -r requirements.txt

# cấu trúc dữ liệu mong đợi
# goi_01/seed/    <- giải nén nguyên bản export COCO từ Roboflow
# goi_01/images/  <- ảnh/video cần đánh nhãn
python pallet_autolabel.py --images goi_01/images --seed goi_01/seed --out goi_01/out
```
Lưu ý: nếu `--images` trỏ vào chính thư mục export (chứa cả ảnh mẫu), dedupe sẽ tự bỏ các ảnh trùng ảnh mẫu
khi khoảng cách pHash ≤ `--dedupe` (mặc định 4). Nhưng an toàn hơn thì tách riêng ảnh chưa gán ra thư mục khác.

## 7. Việc tiếp theo (theo thứ tự)
1. **Giải quyết mục 4** (bbox hay keypoint) và hỏi Minh trước khi code lớn.
2. *(Nếu keypoint)* Thêm xuất **COCO có keypoints**:
   từ box đã refine + θ, sinh 6 điểm theo đúng thứ tự trong `categories[].keypoints` của file export.
   Góc trên/dưới xoay quanh tâm box theo θ; điểm giữa có thể snap theo vị trí chân pallet (cột sáng giữa các lỗ tối
   trong profile cường độ theo trục x). Xuất `_annotations.coco.json` cùng categories gốc để Roboflow nhận.
   Đo thêm sai số keypoint (pixel) trong `seed_eval`.
3. Chạy thật trên 1 gói, đọc `seed_eval.txt` + `report.csv`, chỉnh ngưỡng:
   - Luồng easy < 90% thì tăng `--easy-sim` / `--easy-det`.
   - Luồng easy quá ít ảnh thì giảm ngưỡng hoặc bổ sung ảnh mẫu đa dạng hơn.
   - Còn box sai thì tăng `--sim-thr`; sót pallet thì giảm.
4. Nếu upload YOLO zip lên Roboflow bị lỗi, thêm tuỳ chọn `--out-format coco`.
5. Sau khi script đạt chỉ tiêu: SAM 2 (Apache 2.0) propagate box theo video; rồi bọc webapp
   FastAPI + Celery/Valkey + PostgreSQL. Có vài trăm ảnh đã duyệt thì fine-tune **RF-DETR** thay cho Grounding DINO.

## 8. Quy ước làm việc
- Không sửa/ghi đè dữ liệu gốc của Minh. Mọi output ghi vào thư mục `--out` riêng.
- Muốn xoá file hay upload lên Roboflow thì hỏi Minh trước.
- Mỗi thay đổi pipeline phải chạy lại `seed_eval` và báo con số trước/sau.
