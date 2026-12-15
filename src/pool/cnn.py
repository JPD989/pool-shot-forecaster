"""The ball CNN (a small Faster R-CNN, one class "ball"), used as a "this is a ball" confidence.
This module wraps the network for the pipeline.

Where it comes from
  * Network definition: make_detector(), the architecture used for the training (training/, notebooks 01-05;
    training/README.txt gives the datasets, their licences and the recorded scores).
  * Weights: data/models/cnn_finetuned_data5.pt. Without torch the pipeline runs with the colour detector only
    (scripts/run_pipeline.py --no-cnn).
    The base network was trained on three Roboflow sets (Data 1-3), fine-tuned on rendered pooltool frames of
    overlapping balls (Data 4), then on 741 reviewed 1080p frames of our table with a person playing (Data 5:
    hands and cue in view). Resize (short side / long-side cap): 480 / 800 for the base training and the
    Data 4 fine-tuning, 960 / 1600 for the Data 5 fine-tuning and for inference on full video frames, so a
    ball was ~31-35 px wide (radius ~16-18 px) in the network input of the last stage. The published
    checkpoint scores F1 0.9616 on a 120-image validation sample of the Roboflow sets. The training frames of
    our table come from another phone at another angle, not from the 4K tripod videos; this module scales the
    table crop instead (about 2/3 on the tripod videos) and uses a score threshold of 0.3.

What a Faster R-CNN does (Ren et al. 2015), in four steps
  1. Backbone: a stack of convolutions turns the image into a feature map. Here 5 conv 3x3 + GroupNorm + ReLU
     layers, three of stride 2: one 96-channel feature vector per 8 x 8 pixel cell.
  2. Region proposal network (RPN): at every cell, a 3x3 conv predicts for each of 15 ANCHORS (reference boxes
     of 8, 16, 32, 64, 128 px and aspect ratios 0.75, 1, 1.33 centred on the cell) an "objectness" score and a
     correction (dx, dy, dw, dh) of the anchor. The best-scoring corrected boxes, after non-maximum suppression
     (NMS), are the proposals (here at most 300).
  3. RoI align: the feature map inside each proposal is resampled (bilinear) to a fixed 5 x 5 grid, whatever
     the box size.
  4. Box head: two fully connected layers on those 5 x 5 x 96 features, then a classifier (ball / background:
     the score) and a second box refinement; NMS again per class.
We use only the output boxes and scores. The colour detector (pool.detection) stays the source of the class
and of the sub-pixel centre: a CNN box is a few pixels coarse, i.e. several mm, and the classical methods come
first. The CNN only says whether a colour detection is a ball (and not a hand, the cue, a pocket shadow).

torch / torchvision are imported lazily (inside the functions): the rest of the pipeline runs without them.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pool.io import ROOT

DEFAULT_WEIGHTS = ROOT / "data/models/cnn_finetuned_data5.pt"
TRAIN_RADIUS_PX = 17.0         # ball radius in the network input during the training (see the docstring)
# Chosen on 60 hand-checked frames of session 2026-11-10_redyellow_tripod (crop scales giving ball radii of
# ~6, 9, 12 and 18 px in the network input; thresholds 0.3-0.9): scale 2/3 (ball radius
# ~13.6 px at the table centre, ~12 px on average) and threshold 0.3 contain 246/246 real ball detections
# (0.5: 245/246) and 1/65 false ones, in 0.16 s per frame on one thread. At scale 1 (the training size)
# touching balls are missed more often (8/246 at 0.5); at 1/2 a cue ball in a pocket mouth is missed.
CENTRE_RADIUS_PX = 13.6        # ball radius (px) at the table centre in the network input
THRESHOLD = 0.3


def crop_scale(cam, pose, R_obj: float) -> float:
    """Resize factor of the search crop so that a ball at the table centre has CENTRE_RADIUS_PX in the network
    input (2/3 on session 2026-11-10_redyellow_tripod, where it has 20.4 px in the raw frame)."""
    from pool import detection as det
    from pool import geometry as g
    centre = g.table_to_pixel(np.array([[pose.length / 2, pose.width / 2]]), cam, pose, R_obj)
    return float(CENTRE_RADIUS_PX / det.expected_radius(centre, cam, pose, R_obj)[0])


def make_detector():
    """The network (its resize settings are overridden in ball_boxes): custom 5-layer backbone,
    one feature map (stride 8),
    anchors 8-128 px, RoI align 5 x 5, a two-layer box head, 2 classes (background, ball)."""
    from torch import nn
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.rpn import AnchorGenerator
    from torchvision.models.detection.faster_rcnn import TwoMLPHead
    from torchvision.ops import MultiScaleRoIAlign

    layers = []
    channels = 3
    for out, stride in [(32, 2), (48, 2), (64, 2), (96, 1), (96, 1)]:
        layers.extend([nn.Conv2d(channels, out, 3, stride, 1, bias=False),
                       nn.GroupNorm(8, out), nn.ReLU(inplace=True)])
        channels = out
    backbone = nn.Sequential(*layers)
    backbone.out_channels = channels
    anchors = AnchorGenerator(((8, 16, 32, 64, 128),), ((0.75, 1.0, 1.33),))
    pool = MultiScaleRoIAlign(["0"], output_size=5, sampling_ratio=2)
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    return FasterRCNN(backbone, num_classes=None, min_size=480, max_size=800,
                      rpn_anchor_generator=anchors, box_roi_pool=pool,
                      box_head=TwoMLPHead(channels * 5 * 5, 256),
                      box_predictor=FastRCNNPredictor(256, 2),
                      rpn_pre_nms_top_n_train=1000, rpn_post_nms_top_n_train=500,
                      rpn_pre_nms_top_n_test=600, rpn_post_nms_top_n_test=300)


def load_ball_cnn(path: str | Path = DEFAULT_WEIGHTS, threads: int | None = 1):
    """The network with its weights, in evaluation mode, on the CPU. threads = torch.set_num_threads (1 in the
    pipeline's worker processes: the processes are the parallelism; None = leave torch's default)."""
    import torch
    if threads is not None:
        torch.set_num_threads(threads)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: CNN weights not found (expected at data/models/cnn_finetuned_data5.pt; "
                                f"run the pipeline with --no-cnn without them)")
    net = make_detector()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    return net


def ball_boxes(net, img_bgr: np.ndarray, box, scale: float, threshold: float = 0.5) -> np.ndarray:
    """Ball boxes of the network on the crop `box` = (x0, y0, x1, y1) of a raw frame (e.g.
    detection.search_region(...).box), the crop resized by `scale` first (cv2.INTER_AREA).

    The network's own resize (min_size / max_size) is set to the crop's size, i.e. switched off: the scale is
    chosen here, from the expected ball radius (scale ~ TRAIN_RADIUS_PX / r), not from the image size as in the
    training code (the 1080p training frames went to 960 px; a 4K crop at scale 1 already has balls of that size).
    Returns an (N, 5) array [x0, y0, x1, y1, score] in raw-frame pixels, score >= threshold."""
    import torch
    x0, y0, x1, y1 = (int(round(c)) for c in box)
    crop = img_bgr[y0:y1, x0:x1]
    if scale != 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = crop.shape[:2]
    net.transform.min_size = (min(h, w),)               # resize factor min(min/short, max/long) = 1
    net.transform.max_size = max(h, w)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    with torch.inference_mode():
        image = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
        pred = net([image])[0]
    keep = pred["scores"] >= threshold
    boxes = pred["boxes"][keep].numpy().astype(float) / scale
    boxes[:, [0, 2]] += x0
    boxes[:, [1, 3]] += y0
    return np.column_stack([boxes, pred["scores"][keep].numpy().astype(float)])


def score_at(points: np.ndarray, boxes: np.ndarray, radii=None, grow: float = 0.5) -> np.ndarray:
    """For each point (u, v): the highest score of the boxes containing it, each box grown by grow x r on every
    side (r = the point's radius in px, `radii`; 0 if None), 0 if none. boxes: (N, 5) from ball_boxes."""
    pts = np.atleast_2d(np.asarray(points, float)).reshape(-1, 2)
    out = np.zeros(len(pts))
    if not len(boxes) or not len(pts):
        return out
    m = np.zeros(len(pts)) if radii is None else grow * np.asarray(radii, float)
    u, v = pts[:, :1], pts[:, 1:]
    inside = ((boxes[:, 0] - m[:, None] <= u) & (u <= boxes[:, 2] + m[:, None])
              & (boxes[:, 1] - m[:, None] <= v) & (v <= boxes[:, 3] + m[:, None]))     # (points, boxes)
    return np.where(inside, boxes[:, 4][None, :], 0.0).max(axis=1)


class BallCNN:
    """A callable for pipeline.FastDetector: (img_bgr, box) -> (N, 5) boxes, with the weights loaded once.
    The tests use any other callable with the same signature (no torch needed)."""

    def __init__(self, path: str | Path = DEFAULT_WEIGHTS, scale: float = 2 / 3, threshold: float = THRESHOLD,
                 threads: int | None = 1):
        self.net = load_ball_cnn(path, threads)
        self.scale, self.threshold = scale, threshold

    def __call__(self, img_bgr, box) -> np.ndarray:
        return ball_boxes(self.net, img_bgr, box, self.scale, self.threshold)
