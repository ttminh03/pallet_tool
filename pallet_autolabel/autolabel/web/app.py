#!/usr/bin/env python3
"""
Webapp sửa nhãn pallet + tự động đánh nhãn (chạy local, 1 người dùng).

  python webapp.py --data ../webapp_data --port 8000   -> mở http://localhost:8000

Luồng làm việc
  1. Upload ảnh (file lẻ hoặc .zip; zip export COCO của Roboflow thì nhập luôn nhãn).
  2. Sửa tay vài ảnh -> "Lưu & duyệt" (thành ảnh mẫu).
  3. "Tự động đánh nhãn": dùng ảnh đã duyệt làm mẫu, gán các ảnh còn lại, chấm điểm tự tin.
  4. Danh sách xếp ảnh kém tự tin nhất lên đầu -> sửa -> duyệt -> chạy lại tự động (mẫu nhiều hơn, tốt hơn).
  5. "Xuất Roboflow": zip COCO có keypoints (giống bản Roboflow export) để upload.

Lưu trữ (thư mục --data): images/ (ảnh), labels.json (nhãn + trạng thái), meta.json (lớp/keypoint).
Chỉ dùng thành phần MIT/BSD/Apache: FastAPI, uvicorn, python-multipart + pipeline trong pallet_autolabel.py.
"""
import argparse
import io
import json
import threading
import time
import traceback
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image

from .. import core as pa
from ..config import load_profile, profile_args
from ..device import pick_device

HERE = Path(__file__).parent

# Lớp/keypoint + template mặc định lấy từ profile (xem autolabel/profiles); đặt lại trong main()
PROFILE = load_profile(None)
DEFAULT_META = PROFILE["classes"]
DEFAULT_TEMPLATE = PROFILE.get("template") or []


def set_profile(prof):
    global PROFILE, DEFAULT_META, DEFAULT_TEMPLATE
    PROFILE, DEFAULT_META, DEFAULT_TEMPLATE = prof, prof["classes"], prof.get("template") or []


# ============================================================ lưu trữ
class Store:
    def __init__(self, root: Path):
        self.root = root
        self.img_dir = root / "images"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.labels = self._read("labels.json", {})
        self.meta = self._read("meta.json", DEFAULT_META)

    def _read(self, name, default):
        f = self.root / name
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else json.loads(json.dumps(default))

    def _write(self, name, obj):
        tmp = self.root / (name + ".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.root / name)  # ghi nguyên tử: tắt ngang không hỏng file

    def save(self):
        with self.lock:
            self._write("labels.json", self.labels)
            self._write("meta.json", self.meta)

    @property
    def K(self):
        return len(self.kp_cat().get("keypoints", []))

    def kp_cat(self):
        return next((c for c in self.meta["categories"] if c["id"] == self.meta["kp_cat_id"]), {})

    def add_image(self, name: str, data: bytes) -> bool:
        if Path(name).suffix.lower() not in pa.IMG_EXT:
            return False
        name = Path(name).name  # chỉ lấy tên file (chặn zip có đường dẫn ../)
        (self.img_dir / name).write_bytes(data)
        w, h = Image.open(io.BytesIO(data)).size
        with self.lock:
            rec = self.labels.get(name)
            if rec is None:
                self.labels[name] = dict(w=w, h=h, status="none", anns=[], conf=None, reason="", updated=time.time())
            else:
                rec.update(w=w, h=h)
        return True

    def template(self):
        """Template keypoint (u, v) từ ảnh đã duyệt, nắn thẳng; chưa có thì dùng mặc định."""
        uv = []
        for r in self.labels.values():
            if r["status"] != "manual":
                continue
            for a in r["anns"]:
                x1, y1, x2, y2 = a["bbox"]
                k = a.get("kps") or []
                if len(k) == self.K and x2 > x1 and y2 > y1:
                    uv.append([[(x - x1) / (x2 - x1), (y - y1) / (y2 - y1)] for x, y, _ in k])
        if uv:
            t = pa.regularize_template(np.mean(np.array(uv), axis=0))
            return np.asarray(t).tolist()
        return DEFAULT_TEMPLATE if self.K and self.K == len(DEFAULT_TEMPLATE) else []


def add_video(store: Store, filename: str, data: bytes, every: int) -> int:
    """Tách frame video (mỗi `every` frame lấy 1) thành ảnh PNG tên <tên video>_<số frame 6 chữ số>.png
    -> cùng kiểu tên với ảnh Roboflow, nên các tính năng theo video (bám nhãn) dùng được ngay."""
    import tempfile
    stem = Path(filename).stem.replace(" ", "_")
    # Windows không cho mở lại file tạm đang mở -> ghi xong đóng lại rồi mới đọc, cuối cùng tự xoá
    tmp = tempfile.NamedTemporaryFile(suffix=Path(filename).suffix, delete=False)
    try:
        tmp.write(data)
        tmp.close()
        cap, i, n = cv2.VideoCapture(tmp.name), 0, 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % max(1, every) == 0:
                ok2, buf = cv2.imencode(".png", fr)
                if ok2 and store.add_image(f"{stem}_{i:06d}.png", buf.tobytes()):
                    n += 1
            i += 1
        cap.release()
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return n


def import_coco(store: Store, d: dict, status: str) -> int:
    """Nhập nhãn từ 1 file COCO (Roboflow export). Trả về số ảnh có nhãn được nhập."""
    kp_cat = next((c for c in d.get("categories", []) if c.get("keypoints")), None)
    if kp_cat:  # theo đúng lớp/keypoint của file export
        store.meta = {"categories": d["categories"], "kp_cat_id": kp_cat["id"]}
    anns = {}
    for a in d.get("annotations", []):
        x, y, w, h = a["bbox"]
        k = a.get("keypoints") or []
        anns.setdefault(a["image_id"], []).append(
            dict(bbox=[x, y, x + w, y + h], kps=[k[i:i + 3] for i in range(0, len(k), 3)]))
    n = 0
    with store.lock:
        for im in d.get("images", []):
            name = pa.orig_name(Path(im["file_name"]))
            rec = store.labels.get(name)
            if rec is None or im["id"] not in anns:
                continue
            rec.update(anns=anns[im["id"]], status=status, conf=None if status == "manual" else 0.5,
                       reason="imported", updated=time.time())
            n += 1
    return n


# ============================================================ tự động đánh nhãn (chạy nền)
class AutoLabeler:
    def __init__(self, store: Store, args):
        self.store, self.args = store, args
        self.pipe = None  # nạp model lần đầu chạy (mất ~10 s)
        self.state = dict(running=False, done=0, total=0, msg="Chưa chạy", error="")
        self.lock = threading.Lock()
        self.cancel = threading.Event()

    def stop(self):
        """Dừng sau ảnh đang xử lý; nhãn của các ảnh đã xong vẫn giữ."""
        if self.state["running"]:
            self.cancel.set()
            self.state["msg"] = "Đang dừng..."
        return self.state["running"]

    def start(self, only_unlabeled: bool, track_only: bool = False, build_only: bool = False):
        with self.lock:
            if self.state["running"]:
                return False
            self.state = dict(running=True, done=0, total=0, msg="Đang chuẩn bị...", error="")
            self.cancel.clear()
        threading.Thread(target=self._run, args=(only_unlabeled, track_only, build_only), daemon=True).start()
        return True

    def _run(self, only_unlabeled, track_only=False, build_only=False):
        try:
            if build_only:
                self._build_model()
            elif track_only:
                n = self._track()
                self.state["msg"] = f"Bám theo video: thay {n} ảnh"
            else:
                self._work(only_unlabeled)
        except Exception as e:  # báo lỗi lên giao diện thay vì chết im lặng
            traceback.print_exc()
            self.state.update(error=f"{type(e).__name__}: {e}", msg="Lỗi")
        finally:
            self.state["running"] = False
            try:  # trả bộ nhớ đệm GPU khi rảnh (để CLI / việc khác chạy song song không thiếu bộ nhớ)
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _work(self, only_unlabeled):
        st = self.store
        with st.lock:
            recs = {k: json.loads(json.dumps(v)) for k, v in st.labels.items()}
        seeds_meta = [(n, r) for n, r in recs.items() if r["status"] == "manual" and r["anns"]]
        if len(seeds_meta) < 2:
            raise RuntimeError("Cần ít nhất 2 ảnh đã duyệt có pallet để làm mẫu")
        targets = [n for n, r in recs.items() if r["status"] != "manual"
                   and (not only_unlabeled or r["status"] == "none")]
        self.state.update(total=len(targets), msg=f"Nạp {len(seeds_meta)} ảnh mẫu...")

        a = self.args
        model = pa.load_label_model(st.root / "model")
        if model is None:  # chưa có model -> build từ ảnh đã duyệt rồi lưu, lần sau khỏi đọc lại
            model = self._build_model(seeds_meta)
        else:
            self._ensure_pipe()
            self.state["msg"] = f"Dùng model build lúc {model['built_at']} ({model['n_images']} ảnh duyệt)"
        for k in ("emb_model", "det_model"):  # vector trong model chỉ so được với đúng model đã build
            if model.get(k) and model[k] != getattr(a, k):
                raise RuntimeError(f"Model build bằng {k}={model[k]}, profile đang dùng {getattr(a, k)}: "
                                   "bấm Build model lại (hoặc chạy đúng profile lúc build)")
        tmpl, cm = pa.apply_label_model(self.pipe, model)
        if not getattr(a, "legs", True):
            cm = None  # profile tắt luật riêng cho pallet
        if tmpl is not None and not len(tmpl):
            tmpl = None

        self.state["msg"] = "Đang đánh nhãn"
        for i, n in enumerate(targets, 1):
            if self.cancel.is_set():
                st.save()
                self.state["msg"] = f"Đã dừng: xong {i - 1}/{len(targets)} ảnh"
                return
            img = pa.load_rgb(st.img_dir / n)
            boxes, info = self.pipe.run(img)
            thetas = info.get("thetas", [None] * len(boxes))
            modes = []
            if tmpl is not None and len(tmpl):
                layouts = [self.pipe.nearest_layout(e) for e in info.get("embs", [])]
                boxes, kps, modes, quals = pa.keypoints_for(img, boxes, thetas, tmpl, cm, a.easy_deg, layouts,
                                                            raw_boxes=info.get("raw_boxes"))
            else:
                kps, quals = [[] for _ in boxes], []
            conf = pa.confidence(info, modes, a.easy_deg, quals)
            reason = info.get("reason", "")
            if modes and "template" in modes:
                reason = "legs_not_found"
            elif quals and any(q and pa.geom_score(q) < 0.5 for q in quals):
                q = min((q for q in quals if q), key=pa.geom_score)
                reason = ("box cụt (màu pallet tràn ra ngoài)" if q.get("trunc", 0) >= 0.15 else
                          "mẫu giống nhất chưa đủ giống" if q.get("exemplar") else
                          "chân giữa lệch" if q.get("mid_dev", 0) >= 0.05 else "3 chân rộng chênh nhau")
            elif modes and "exemplar" in modes:
                reason = "mượn bố cục ảnh mẫu giống nhất"
            with st.lock:
                r = st.labels.get(n)
                if r is not None and r["status"] != "manual":  # người dùng vừa duyệt tay thì không ghi đè
                    r.update(status="auto", conf=conf, reason=reason, updated=time.time(), mode=";".join(modes),
                             anns=[dict(bbox=[float(v) for v in b], kps=[[float(x), float(y), int(v)] for x, y, v in k])
                                   for b, k in zip(boxes, kps)])
            self.state["done"] = i
            if i % 10 == 0:
                st.save()
        st.save()
        n_tr = self._track() if a.track else 0  # ảnh kém tự tin: bám nhãn từ frame tốt gần nhất trong cùng video
        self.state["msg"] = f"Xong {len(targets)} ảnh" + (f", {n_tr} ảnh bám theo video" if n_tr else "")


    def _ensure_pipe(self):
        if self.pipe is None:
            self.state["msg"] = "Nạp model (Grounding DINO + DINOv2)..."
            self.pipe = pa.Pipeline(self.args)
        self.pipe.a = self.args

    def manual_fingerprint(self):
        """Dấu vân tay tập ảnh đã duyệt (tên + thời điểm sửa) -> biết model đã cũ chưa."""
        import hashlib
        with self.store.lock:
            items = sorted((n, round(r.get("updated", 0), 3)) for n, r in self.store.labels.items()
                           if r["status"] == "manual" and r["anns"])
        return hashlib.md5(json.dumps(items).encode()).hexdigest(), len(items)

    def _build_model(self, seeds_meta=None):
        st = self.store
        if seeds_meta is None:
            with st.lock:
                seeds_meta = [(n, json.loads(json.dumps(r))) for n, r in st.labels.items()
                              if r["status"] == "manual" and r["anns"]]
        if len(seeds_meta) < 2:
            raise RuntimeError("Cần ít nhất 2 ảnh đã duyệt có pallet để build model")
        fp, _ = self.manual_fingerprint()
        K = st.K
        seeds, seed_kps = [], []
        for i, (n, r) in enumerate(seeds_meta, 1):
            self.state.update(msg=f"Build model: đọc ảnh duyệt {i}/{len(seeds_meta)}")
            seeds.append((pa.load_rgb(st.img_dir / n), [a["bbox"] for a in r["anns"]]))
            seed_kps.append([a.get("kps") if len(a.get("kps") or []) == K else None for a in r["anns"]])
        tmpl = np.array(st.template()) if K else None
        self._ensure_pipe()
        self.state["msg"] = f"Build model: dựng mẫu từ {len(seeds)} ảnh duyệt (chạy detector trên từng ảnh)..."
        self.state.update(total=len(seeds), done=0)
        model = pa.build_label_model(self.pipe, seeds, seed_kps, tmpl, [n for n, _ in seeds_meta], fp,
                                     classes=dict(st.meta),
                                     progress=lambda d, t: self.state.update(
                                         done=d, total=t, msg="Build model: chạy detector trên ảnh duyệt"))
        pa.save_label_model(model, st.root / "model")
        self.state["msg"] = f"Đã build model từ {len(seeds)} ảnh duyệt"
        return pa.load_label_model(st.root / "model")

    def model_info(self):
        m = pa.load_label_model(self.store.root / "model")
        fp, n_now = self.manual_fingerprint()
        if m is None:
            return dict(exists=False, n_manual=n_now)
        return dict(exists=True, built_at=m["built_at"], n_images=m["n_images"], n_manual=n_now,
                    stale=m.get("fingerprint") != fp, profile=PROFILE["name"],
                    mismatch=m.get("emb_model") not in (None, "", self.args.emb_model))

    def _track(self):
        st = self.store
        self.state.update(msg="Bám nhãn theo video", done=0, total=0)
        with st.lock:
            recs = json.loads(json.dumps(st.labels))
        m = pa.load_label_model(st.root / "model")
        n_tr = pa.propagate_video(
            recs, lambda nm: cv2.imread(str(st.img_dir / nm)),
            progress=lambda d, t: self.state.update(done=d, total=t),
            rho=(m.get("cm") or {}).get("rho") if m else None)
        with st.lock:
            for n, r in recs.items():
                cur = st.labels.get(n)
                # chỉ ghi ảnh vừa được thay bằng nhãn bám; bỏ qua ảnh người dùng vừa duyệt trong lúc chạy
                if r.get("mode") == "track" and cur is not None and cur["status"] != "manual" \
                        and r["anns"] != cur["anns"]:
                    cur.update(status="auto", anns=r["anns"], conf=r["conf"], reason=r["reason"],
                               mode="track", updated=time.time())
        st.save()
        return n_tr


# ============================================================ API
def create_app(data_dir: Path, args) -> FastAPI:
    store = Store(data_dir)
    auto = AutoLabeler(store, args)
    app = FastAPI(title="Pallet label")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (HERE / "static" / "index.html").read_text(encoding="utf-8")

    @app.get("/api/meta")
    def meta():
        c = store.kp_cat()
        return dict(keypoints=c.get("keypoints", []), skeleton=c.get("skeleton", []),
                    class_name=c.get("name", "pallet"), template=store.template())

    @app.get("/api/images")
    def images():
        with store.lock:
            return [dict(name=n, status=r["status"], conf=r["conf"], reason=r.get("reason", ""),
                         n=len(r["anns"])) for n, r in store.labels.items()]

    @app.get("/api/image/{name}")
    def image(name: str):
        f = store.img_dir / Path(name).name
        if not f.exists():
            raise HTTPException(404)
        return FileResponse(f)

    @app.get("/api/labels/{name}")
    def get_labels(name: str):
        r = store.labels.get(name)
        if r is None:
            raise HTTPException(404)
        return r

    @app.put("/api/labels/{name}")
    def put_labels(name: str, body: dict):
        with store.lock:
            r = store.labels.get(name)
            if r is None:
                raise HTTPException(404)
            anns = []
            for a in body.get("anns", []):
                x1, y1, x2, y2 = a["bbox"]
                anns.append(dict(bbox=[min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)],
                                 kps=[[float(x), float(y), int(v)] for x, y, v in a.get("kps", [])]))
            r.update(anns=anns, status=body.get("status", "manual"), updated=time.time())
            if r["status"] == "manual":
                r.update(conf=None, reason="")
        store.save()
        return dict(ok=True)

    @app.post("/api/upload")
    async def upload(files: list[UploadFile] = File(...), label_status: str = Form("manual"),
                     video_every: int = Form(10)):
        """Dữ liệu thô: ảnh lẻ, cả thư mục ảnh, video (.mp4/.avi/.mov/.mkv, tách 1/video_every frame) hoặc .zip.
        Zip có file COCO .json thì nhập nhãn với trạng thái label_status
        (manual = đã duyệt, dùng làm mẫu; auto = gợi ý, cần xem lại)."""
        n_img, n_lbl, n_vid, cocos = 0, 0, 0, []
        for f in files:
            data = await f.read()
            if Path(f.filename).suffix.lower() in pa.VID_EXT:
                n_img += add_video(store, Path(f.filename).name, data, video_every)
                n_vid += 1
            elif f.filename.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    for m in z.infolist():
                        if m.is_dir():
                            continue
                        if m.filename.lower().endswith(".json"):
                            try:
                                cocos.append(json.loads(z.read(m)))
                            except Exception:
                                pass
                        elif Path(m.filename).suffix.lower() in pa.VID_EXT:
                            n_img += add_video(store, Path(m.filename).name, z.read(m), video_every)
                            n_vid += 1
                        elif store.add_image(pa.orig_name(Path(m.filename)), z.read(m)):
                            n_img += 1
            elif f.filename.lower().endswith(".json"):
                cocos.append(json.loads(data))
            elif store.add_image(pa.orig_name(Path(f.filename)), data):
                n_img += 1
        for d in cocos:
            if isinstance(d, dict) and {"images", "annotations"} <= d.keys():
                n_lbl += import_coco(store, d, "manual" if label_status == "manual" else "auto")
        store.save()
        return dict(images=n_img, labels=n_lbl, videos=n_vid)

    @app.post("/api/delete")
    def delete(body: dict):
        """Xoá ảnh khỏi app: file ảnh + nhãn chuyển vào thùng rác trash/<thời điểm>/ (khôi phục được bằng tay)."""
        if auto.state["running"]:
            raise HTTPException(409, "Đang chạy tự động, dừng trước rồi mới xoá")
        names = [Path(n).name for n in body.get("names", [])]
        trash = store.root / "trash" / time.strftime("%Y%m%d_%H%M%S")
        moved = {}
        with store.lock:
            for n in names:
                r = store.labels.pop(n, None)
                f = store.img_dir / n
                if r is None and not f.exists():
                    continue
                trash.mkdir(parents=True, exist_ok=True)
                if f.exists():
                    f.replace(trash / n)
                moved[n] = r
            if moved:
                (trash / "labels.json").write_text(json.dumps(moved, ensure_ascii=False), encoding="utf-8")
        store.save()
        return dict(deleted=len(moved), trash=str(trash.relative_to(store.root)) if moved else "")

    @app.post("/api/autolabel")
    def autolabel(body: dict):
        if not auto.start(bool(body.get("only_unlabeled")), bool(body.get("track_only")),
                          bool(body.get("build_only"))):
            raise HTTPException(409, "Đang chạy")
        return dict(ok=True)

    @app.post("/api/reset_auto")
    def reset_auto():
        """Xoá mọi nhãn tự động (ảnh về 'chưa nhãn'), GIỮ ảnh đã duyệt. Sao lưu labels.json trước khi xoá."""
        if auto.state["running"]:
            raise HTTPException(409, "Đang chạy tự động, dừng trước đã")
        with store.lock:
            bk = store.root / f"labels_backup_{time.strftime('%Y%m%d_%H%M%S')}.json"
            bk.write_text(json.dumps(store.labels, ensure_ascii=False), encoding="utf-8")
            n = 0
            for r in store.labels.values():
                if r["status"] == "auto":
                    r.update(status="none", anns=[], conf=None, reason="", mode="", updated=time.time())
                    n += 1
        store.save()
        return dict(cleared=n, backup=bk.name)

    @app.post("/api/reset_all")
    def reset_all(body: dict):
        """Xoá TOÀN BỘ dữ liệu của app (ảnh + nhãn + cấu hình lớp) để làm bộ dữ liệu khác.
        Không xoá hẳn: chuyển images/ và labels.json vào trash/<thời điểm>_toan_bo/ (khôi phục bằng tay)."""
        if body.get("confirm") != "XOA":
            raise HTTPException(400, "Cần xác nhận bằng chữ XOA")
        if auto.state["running"]:
            raise HTTPException(409, "Đang chạy tự động, dừng trước đã")
        with store.lock:
            n = len(store.labels)
            trash = store.root / "trash" / (time.strftime("%Y%m%d_%H%M%S") + "_toan_bo")
            trash.mkdir(parents=True, exist_ok=True)
            store.img_dir.replace(trash / "images")
            for f in ("labels.json", "meta.json"):
                if (store.root / f).exists():
                    (store.root / f).replace(trash / f)
            store.img_dir.mkdir()
            store.labels = {}
            store.meta = json.loads(json.dumps(DEFAULT_META))
            if (store.root / "model").exists():
                (store.root / "model").replace(trash / "model")
        store.save()
        auto.pipe = None  # mẫu dương/âm cũ không còn dùng
        return dict(deleted=n, trash=str(trash.relative_to(store.root)))

    @app.post("/api/autolabel/stop")
    def autolabel_stop():
        return dict(stopping=auto.stop())

    @app.get("/api/model")
    def model_info():
        return auto.model_info()

    @app.get("/api/autolabel")
    def autolabel_state():
        return auto.state

    @app.get("/api/export")
    def export(which: str = "all"):
        """which = manual (chỉ ảnh đã duyệt) | all (cả ảnh tự động)."""
        keep = {"manual"} if which == "manual" else {"manual", "auto"}
        meta = pa.SeedMeta()
        meta.categories, meta.kp_cat_id = store.meta["categories"], store.meta["kp_cat_id"]
        meta.kp_names = store.kp_cat().get("keypoints", [])
        with store.lock:
            items = [(store.img_dir / n, r["w"], r["h"], [a["bbox"] for a in r["anns"]],
                      [a.get("kps") or None for a in r["anns"]])
                     for n, r in sorted(store.labels.items()) if r["status"] in keep]
        if not items:
            raise HTTPException(400, "Chưa có ảnh nào để xuất")
        out = store.root / "exports"
        out.mkdir(exist_ok=True)
        name = f"roboflow_{which}_{time.strftime('%Y%m%d_%H%M%S')}"
        z = pa.package_coco(out, name, items, meta)
        return FileResponse(z, filename=z.name, media_type="application/zip")

    @app.get("/api/stats")
    def stats():
        with store.lock:
            s = {"none": 0, "auto": 0, "manual": 0}
            for r in store.labels.values():
                s[r["status"]] = s.get(r["status"], 0) + 1
            return s

    @app.exception_handler(RuntimeError)
    def _err(_, e):
        return JSONResponse(status_code=400, content=dict(detail=str(e)))

    return app


def main():
    ap = argparse.ArgumentParser(description="Webapp sửa nhãn + tự động đánh nhãn")
    ap.add_argument("--data", type=Path, default=Path.cwd() / "webapp_data", help="thư mục lưu ảnh + nhãn + model")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 để máy khác trong mạng LAN truy cập (không có đăng nhập!)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--profile", default=None, help="profile cấu hình (mặc định pallet): autolabel --list-profiles")
    ap.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"], help="mặc định auto: GPU nếu dùng được")
    ap.add_argument("--prompt"); ap.add_argument("--det-model"); ap.add_argument("--det-type"); ap.add_argument("--emb-model")
    ap.add_argument("--det-thr", type=float); ap.add_argument("--sim-thr", type=float)
    ap.add_argument("--easy-deg", type=float); ap.add_argument("--easy-sim", type=float)
    ap.add_argument("--easy-det", type=float); ap.add_argument("--refine-pad", type=float)
    ap.add_argument("--no-track", dest="track", action="store_false", default=None, help="tắt bám nhãn theo video")
    a = ap.parse_args()
    import uvicorn
    prof = load_profile(a.profile)
    set_profile(prof)
    args = profile_args(prof)
    args.update({k: v for k, v in vars(a).items() if v is not None and k not in ("data", "host", "port", "profile")})
    args["device"] = pick_device(a.device)
    pipe_args = SimpleNamespace(**args)
    print(f"Profile: {prof['name']} — detector {pipe_args.det_model}, embedder {pipe_args.emb_model}")
    print(f"Dữ liệu: {a.data.resolve()}\nMở trình duyệt: http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}")
    uvicorn.run(create_app(a.data, pipe_args), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
