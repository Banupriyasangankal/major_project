
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class LaneUNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.pool = nn.MaxPool2d(2, 2)

        self.enc1 = DoubleConv(3, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)

        self.bottleneck = DoubleConv(256, 512)

        self.up4 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.dec4 = DoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec3 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec1 = DoubleConv(64, 32)

        self.output = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)

        e2 = self.enc2(self.pool(e1))

        e3 = self.enc3(self.pool(e2))

        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(
            torch.cat([self.up4(b), e4], dim=1)
        )

        d3 = self.dec3(
            torch.cat([self.up3(d4), e3], dim=1)
        )

        d2 = self.dec2(
            torch.cat([self.up2(d3), e2], dim=1)
        )

        d1 = self.dec1(
            torch.cat([self.up1(d2), e1], dim=1)
        )

        return self.output(d1)


class LaneDetector:
    """U-Net lane detector with reusable segmentation mask."""

    def __init__(self, checkpoint_path):

        self.device = torch.device("cpu")

        self.model = LaneUNet().to(self.device)

        checkpoint = torch.load(
            str(checkpoint_path),
            map_location=self.device,
            weights_only=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        self.model.eval()

        self.threshold = 0.5

        # Retain the latest pixel-level lane mask.
        self.last_mask = None

        print(f"Lane U-Net loaded: {checkpoint_path}")

        print(
            f"Validation Dice: "
            f"{checkpoint.get('val_dice', 'N/A')}"
        )

        print(
            f"Validation IoU: "
            f"{checkpoint.get('val_iou', 'N/A')}"
        )

    def estimate_lane_drift(self):
        """
        Experimental camera-centre offset estimate.
        This is not a validated vehicle lane-departure detector.
        """
        if self.last_mask is None:
            return None

        mask = self.last_mask
        height, width = mask.shape

        if height < 20 or width < 20:
            return None

        # Inspect the lower road region.
        y_start = int(height * 0.55)
        y_end = int(height * 0.90)
        roi = mask[y_start:y_end, :]

        column_counts = roi.sum(axis=0).astype(np.float32)
        smooth = np.convolve(
            column_counts,
            np.ones( nine := 9, dtype=np.float32) / nine,
            mode="same"
        )

        # Search separately for left and right lane markings.
        left_start, left_end = int(width * 0.08), int(width * 0.48)
        right_start, right_end = int(width * 0.52), int(width * 0.92)

        left_x = left_start + int(
            np.argmax(smooth[left_start:left_end])
        )
        right_x = right_start + int(
            np.argmax(smooth[right_start:right_end])
        )

        support_required = max(5, int((y_end - y_start) * 0.025))

        left_support = int(
            roi[:, max(0, left_x - 6):min(width, left_x + 7)].sum()
        )
        right_support = int(
            roi[:, max(0, right_x - 6):min(width, right_x + 7)].sum()
        )

        lane_width = right_x - left_x

        # Do not estimate when both lane boundaries are not clear.
        if (
            left_support < support_required
            or right_support < support_required
            or lane_width < width * 0.25
            or lane_width > width * 0.85
        ):
            return None

        lane_center = (left_x + right_x) / 2.0
        offset_ratio = (lane_center - width / 2.0) / width

        status = (
            "possible_lane_drift"
            if abs(offset_ratio) > 0.18
            else "centered"
        )

        return {
            "status": status,
            "offset_ratio": float(offset_ratio),
            "left_boundary_x": int(left_x),
            "right_boundary_x": int(right_x),
        }

    @torch.inference_mode()
    def predict(self, image):

        self.last_mask = None

        if (
            image is None
            or image.ndim != 3
            or image.shape[2] != 3
        ):
            return []

        original_h, original_w = image.shape[:2]

        # Convert OpenCV BGR image to RGB.
        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Match Kaggle PIL inference preprocessing exactly.
        pil_image = Image.fromarray(rgb_image)

        resized_image = pil_image.resize((320, 256))

        image_array = (
            np.array(resized_image, dtype=np.float32) / 255.0
        )

        tensor = torch.from_numpy(
            image_array
        ).permute(2, 0, 1).unsqueeze(0)

        tensor = tensor.to(self.device)

        # Model prediction.
        logits = self.model(tensor)

        probabilities = torch.sigmoid(
            logits
        )[0, 0].cpu().numpy()

        # Resize prediction to original image dimensions.
        probabilities = cv2.resize(
            probabilities,
            (original_w, original_h),
            interpolation=cv2.INTER_LINEAR
        )

        # Apply confidence threshold.
        binary_mask = (
            probabilities >= self.threshold
        ).astype(np.uint8)

        # Save full-resolution lane mask.
        self.last_mask = binary_mask.copy()

        # Find connected lane regions.
        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                binary_mask,
                connectivity=8
            )
        )

        detections = []

        for component_id in range(1, count):

            x, y, w, h, area = stats[component_id]

            if area < 8:
                continue

            component = labels == component_id

            confidence = float(
                probabilities[component].mean()
            )

            detections.append({
                "type": "lane",
                "label": "lane_marking",
                "confidence": confidence,
                "bbox": [
                    float(x),
                    float(y),
                    float(x + w),
                    float(y + h)
                ]
            })

        return detections
