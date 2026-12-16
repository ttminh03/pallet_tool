"""Gom các hàm dùng chung (để web / script ngoài gọi gọn: from autolabel import core as pa)."""
from .dataio import (IMG_EXT, VID_EXT, SeedMeta, load_rgb, load_seed_labels, list_images, orig_name,  # noqa: F401
                     package, package_coco, draw_preview)
from .geometry import regularize_template  # noqa: F401
from .labelmodel import (apply_label_model, build_label_model, load_label_model,  # noqa: F401
                         pack_label_model, save_label_model)
from .legs import geom_score, learn_pallet_color  # noqa: F401
from .pipeline import Pipeline, confidence, keypoints_for  # noqa: F401
from .tracking import propagate_video, video_key  # noqa: F401
