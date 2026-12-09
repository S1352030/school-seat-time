"""Model2 inference with the feature encoding from the original fall-training runtime."""

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

KP_COG_WEIGHTS = {
    0: 0.06, 1: 0.01, 2: 0.01, 3: 0.01, 4: 0.01,
    5: 0.125, 6: 0.125,
    7: 0.03, 8: 0.03, 9: 0.02, 10: 0.02,
    11: 0.175, 12: 0.175,
    13: 0.06, 14: 0.06,
    15: 0.04, 16: 0.04,
}


POSE_FEATURE_DIM = 17 * 3 + 9  # 60 維


def _avg_valid_points(kps, indices, conf_thresh=0.25):
    pts = [kps[i, :2] for i in indices if kps[i, 2] >= conf_thresh]
    return np.mean(pts, axis=0) if pts else None


def _calc_3pt_angle(a, b, c):
    """計算三點夾角（以 b 為頂點，回傳 0~180 度）。"""
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return None
    cos_val = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


def encode_pose(kps_xyc, img_w, img_h, conf_thresh=0.25):
    norm_kps = np.zeros((17, 3), dtype=np.float32)
    norm_kps[:, 0] = np.clip(kps_xyc[:, 0] / max(img_w, 1), 0.0, 1.0)
    norm_kps[:, 1] = np.clip(kps_xyc[:, 1] / max(img_h, 1), 0.0, 1.0)
    norm_kps[:, 2] = np.clip(kps_xyc[:, 2], 0.0, 1.0)

    valid_mask = norm_kps[:, 2] >= conf_thresh

    w_sum = 0.0
    cog_x, cog_y = 0.5, 0.5
    if np.any(valid_mask):
        wx, wy = 0.0, 0.0
        for idx, wt in KP_COG_WEIGHTS.items():
            if norm_kps[idx, 2] >= conf_thresh:
                wx += norm_kps[idx, 0] * wt
                wy += norm_kps[idx, 1] * wt
                w_sum += wt
        if w_sum > 1e-6:
            cog_x = wx / w_sum
            cog_y = wy / w_sum

    cog_height_ratio = 1.0 - cog_y

    shoulder_mid = _avg_valid_points(norm_kps, [5, 6], conf_thresh)
    hip_mid = _avg_valid_points(norm_kps, [11, 12], conf_thresh)
    head_mid = _avg_valid_points(norm_kps, [0, 1, 2, 3, 4], conf_thresh)
    ankle_mid = _avg_valid_points(norm_kps, [15, 16], conf_thresh)

    torso_visible = (shoulder_mid is not None and hip_mid is not None)
    if torso_visible:
        dx = shoulder_mid[0] - hip_mid[0]
        dy = hip_mid[1] - shoulder_mid[1]
        torso_angle_deg = float(np.degrees(np.arctan2(abs(dx), max(abs(dy), 1e-6))))
        is_inverted = 1.0 if shoulder_mid[1] > hip_mid[1] else 0.0
    else:
        torso_angle_deg = 45.0 if img_w > img_h else 15.0
        is_inverted = 0.0

    torso_angle_norm = torso_angle_deg / 90.0

    knee_angles = []
    for hip_i, knee_i, ankle_i in [(11, 13, 15), (12, 14, 16)]:
        if (
            norm_kps[hip_i, 2] >= conf_thresh
            and norm_kps[knee_i, 2] >= conf_thresh
            and norm_kps[ankle_i, 2] >= conf_thresh
        ):
            ang = _calc_3pt_angle(norm_kps[hip_i, :2], norm_kps[knee_i, :2], norm_kps[ankle_i, :2])
            if ang is not None:
                knee_angles.append(ang)
    knee_angle_deg = float(np.mean(knee_angles)) if knee_angles else 180.0

    if np.sum(valid_mask) >= 2:
        xs = norm_kps[valid_mask, 0]
        ys = norm_kps[valid_mask, 1]
        skel_aspect = float(np.clip((xs.max() - xs.min()) / max(ys.max() - ys.min(), 1e-3), 0.0, 5.0) / 5.0)
    else:
        skel_aspect = float(np.clip((img_w / max(img_h, 1)) / 5.0, 0.0, 1.0))

    crop_aspect = float(np.clip((img_w / max(img_h, 1)) / 5.0, 0.0, 1.0))
    cog_above_ankle = float(ankle_mid[1] - cog_y) if ankle_mid is not None else float(0.85 - cog_y)
    head_above_hip = float(hip_mid[1] - head_mid[1]) if (head_mid is not None and hip_mid is not None) else 0.0
    head_y_norm = float(head_mid[1]) if head_mid is not None else cog_y

    geo_feats = np.array([
        cog_x, cog_y, cog_height_ratio, torso_angle_norm, is_inverted,
        skel_aspect, crop_aspect, cog_above_ankle, head_above_hip,
    ], dtype=np.float32)

    return np.concatenate([norm_kps.flatten(), geo_feats], axis=0)


class PoseCoGFallNet(nn.Module):
    def __init__(self, pose_dim=POSE_FEATURE_DIM, num_classes=2):
        super().__init__()
        backbone = models.resnet18(weights=None)
        vis_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.visual_encoder = backbone

        self.pose_encoder = nn.Sequential(
            nn.Linear(pose_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
        )

        self.fusion_head = nn.Sequential(
            nn.Linear(vis_dim + 64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, img_x, pose_x):
        v_feat = self.visual_encoder(img_x)
        p_feat = self.pose_encoder(pose_x)
        return self.fusion_head(torch.cat([v_feat, p_feat], dim=1))

class PoseCoGClassifier:
    def __init__(self, path, device):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        classes = checkpoint["class_names"]
        self._fall_index = classes.index("fall")
        self._device = device
        self._model = PoseCoGFallNet(
            pose_dim=checkpoint["pose_dim"], num_classes=len(classes),
        )
        self._model.load_state_dict(checkpoint["model_state_dict"])
        self._model.to(device).eval()
        self._preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.inference_mode()
    def predict(self, frame, detections):
        height, width = frame.shape[:2]
        images = []
        features = []
        track_ids = []
        for track_id, (box, keypoints) in detections.items():
            x1, y1, x2, y2 = map(int, box)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
            if min(x2 - x1, y2 - y1) < 20:
                continue
            crop = frame[y1:y2, x1:x2]
            crop_keypoints = keypoints.copy()
            crop_keypoints[:, :2] -= (x1, y1)
            vector = encode_pose(crop_keypoints, x2 - x1, y2 - y1)
            image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            images.append(self._preprocess(image))
            features.append(vector)
            track_ids.append(track_id)
        if not images:
            return {}

        image_batch = torch.stack(images).to(self._device)
        pose_batch = torch.from_numpy(np.stack(features)).to(self._device)
        scores = self._model(image_batch, pose_batch).softmax(dim=1)[:, self._fall_index].tolist()
        return dict(zip(track_ids, scores))
