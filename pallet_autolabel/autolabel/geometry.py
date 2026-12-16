"""Hình học: IoU, NMS, tinh chỉnh box theo cạnh, template keypoint, crop vuông."""
import cv2
import numpy as np
from PIL import Image


def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def nms(boxes, scores, thr=0.5):
    order = np.argsort(scores)[::-1]
    keep = []
    for i in order:
        if all(iou(boxes[i], boxes[j]) < thr for j in keep):
            keep.append(i)
    return keep


def regularize_template(tmpl):
    """Nắn thẳng template: nhãn tay thường hơi nghiêng/chéo (vd. hàng dưới tụt 12px trên 426px).
    Chia điểm thành hàng trên/dưới theo v, ghép mỗi điểm trên với điểm dưới gần nhất theo u thành
    1 chân; mỗi chân dùng chung u, mỗi hàng dùng chung v. Độ nghiêng thật lấy từ θ đo trên ảnh.
    Không ghép được (số điểm lẻ, hàng lệch) thì trả nguyên template."""
    if tmpl is None or len(tmpl) < 2 or len(tmpl) % 2:
        return tmpl
    t = np.array(tmpl, float)
    order = np.argsort(t[:, 1])
    top, bot = list(order[:len(t) // 2]), list(order[len(t) // 2:])
    if t[top, 1].max() >= t[bot, 1].min():
        return tmpl
    out, free = t.copy(), set(bot)
    for i in top:
        j = min(free, key=lambda b: abs(t[b, 0] - t[i, 0]))
        free.discard(j)
        out[[i, j], 0] = (t[i, 0] + t[j, 0]) / 2
    out[top, 1] = t[top, 1].mean()
    out[bot, 1] = t[bot, 1].mean()
    return out


def square_crop(img_rgb: np.ndarray, box, margin=0.1) -> Image.Image:
    """Crop có lề rồi pad thành hình vuông — pallet rất dẹt, nếu không pad
    thì processor center-crop sẽ cắt mất 2 đầu."""
    H, W = img_rgb.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(W, x2 + mx)), int(min(H, y2 + my))
    c = img_rgb[y1:y2, x1:x2]
    if c.size == 0:
        c = np.zeros((8, 8, 3), np.uint8)
    s = max(c.shape[:2])
    canvas = np.full((s, s, 3), 114, np.uint8)
    oy, ox = (s - c.shape[0]) // 2, (s - c.shape[1]) // 2
    canvas[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
    return Image.fromarray(canvas)


def _snap(profile: np.ndarray, center: int, radius: int) -> int:
    lo, hi = max(0, center - radius), min(len(profile), center + radius + 1)
    if hi - lo < 2:
        return center
    return lo + int(np.argmax(profile[lo:hi]))


def refine(gray: np.ndarray, box, pad=0.08, max_change=0.35):
    """Snap 4 cạnh box vào cạnh mạnh nhất gần đó + đo góc nghiêng (độ).
    Trả về (box_mới, theta). theta=None nếu không đo được."""
    H, W = gray.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 4:
        return list(box), None
    px, py = max(2, int(w * pad)), max(2, int(h * pad))
    X1, Y1, X2, Y2 = max(0, x1 - px), max(0, y1 - py), min(W, x2 + px), min(H, y2 + py)
    roi = gray[Y1:Y2, X1:X2]

    # góc nghiêng: trung vị các đoạn thẳng gần ngang (Hough)
    edges = cv2.Canny(roi, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(20, w // 8),
                            minLineLength=max(10, w // 3), maxLineGap=10)
    ang = []
    if lines is not None:
        for lx1, ly1, lx2, ly2 in lines.reshape(-1, 4):  # shape khác nhau giữa các bản OpenCV
            a = np.degrees(np.arctan2(ly2 - ly1, lx2 - lx1))
            a = (a + 90) % 180 - 90
            if abs(a) < 25:
                ang.append(a)
    theta = float(np.median(ang)) if ang else None

    # snap: chỉ tìm trong ±pad quanh cạnh cũ (hiệu chỉnh nhỏ, không đi lạc)
    gy = np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)
    gx = np.abs(cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
    top = Y1 + _snap(gy, y1 - Y1, py)
    bot = Y1 + _snap(gy, y2 - Y1, py)
    left = X1 + _snap(gx, x1 - X1, px)
    right = X1 + _snap(gx, x2 - X1, px)
    nw, nh = right - left, bot - top
    if nw <= 0 or nh <= 0 or abs(nw - w) / w > max_change or abs(nh - h) / h > max_change:
        return list(box), theta
    return [float(left), float(top), float(right), float(bot)], theta


def box_to_keypoints(box, theta, tmpl, W, H):
    """Sinh keypoint từ box đã refine: đặt template (u, v) vào box rồi xoay quanh tâm box theo θ.
    Trả về [[x, y, 2]*K]."""
    x1, y1, x2, y2 = box
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    t = np.radians(theta or 0.0)
    c, s = np.cos(t), np.sin(t)
    out = []
    for u, v in tmpl:
        dx, dy = (u - 0.5) * w, (v - 0.5) * h
        x = float(np.clip(cx + dx * c - dy * s, 0, W - 1))
        y = float(np.clip(cy + dx * s + dy * c, 0, H - 1))
        out.append([x, y, 2])
    return out


def _legs_of(tmpl):
    """Ghép keypoint template thành các chân: [(i_trên, i_dưới)] xếp từ trái sang phải. None nếu không ghép được."""
    t = np.asarray(tmpl, float)
    if len(t) < 2 or len(t) % 2:
        return None
    order = np.argsort(t[:, 1])
    top, free = list(order[:len(t) // 2]), set(order[len(t) // 2:])
    if t[top, 1].max() >= t[list(free), 1].min():
        return None
    legs = []
    for i in top:
        j = min(free, key=lambda b: abs(t[b, 0] - t[i, 0]))
        free.discard(j)
        legs.append((i, j))
    return sorted(legs, key=lambda ij: t[ij[0], 0])


def _runs(on, min_gap):
    """Các đoạn liên tiếp True [start, end), nối các đoạn cách nhau < min_gap."""
    runs, start = [], None
    for i, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i]); start = None
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < min_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return merged


def place_layout(det_box, lay, W, H):
    """Box + keypoint từ bố cục mẫu (tính theo box detector) đặt lên box detector của ảnh mới."""
    x1, y1, x2, y2 = det_box
    f = lambda u, v: [float(np.clip(x1 + u * (x2 - x1), 0, W - 1)), float(np.clip(y1 + v * (y2 - y1), 0, H - 1))]
    b = lay["box"]
    return f(b[0], b[1]) + f(b[2], b[3]), [f(u, v) + [2] for u, v in lay["kps"]]
