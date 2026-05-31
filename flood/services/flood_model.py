import torch
import cv2
import numpy as np
import os

from django.conf import settings

from torchvision import transforms
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn
)

from torchvision.models.detection.faster_rcnn import (
    FastRCNNPredictor
)

from torchvision.models.detection.mask_rcnn import (
    MaskRCNNPredictor
)

# ------------------------------------------------
# DEVICE
# ------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ------------------------------------------------
# LABELS
# ------------------------------------------------

label_map = {
    1: "no-damage",
    2: "minor-damage",
    3: "major-damage",
    4: "destroyed"
}

# ------------------------------------------------
# MODEL PATH
# ------------------------------------------------

MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    "flood",
    "models",
    "final_flood_weights_4.pth"
)

# ------------------------------------------------
# CREATE MODEL
# ------------------------------------------------

model = maskrcnn_resnet50_fpn(
    pretrained=False
)


in_features = (
    model.roi_heads.box_predictor
    .cls_score.in_features
)

model.roi_heads.box_predictor = (
    FastRCNNPredictor(
        in_features,
        num_classes=4
    )
)


in_features_mask = (
    model.roi_heads.mask_predictor
    .conv5_mask.in_channels
)

hidden_layer = 256

model.roi_heads.mask_predictor = (
    MaskRCNNPredictor(
        in_features_mask,
        hidden_layer,
        num_classes=4
    )
)


state_dict = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(state_dict)


model.to(device)

model.eval()


transform = transforms.ToTensor()


def run_inference(image_path):

    image = cv2.imread(image_path)

    original = image.copy()

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image_resized = cv2.resize(
        image_rgb,
        (256, 256)
    )

    tensor = transform(image_resized).to(device)

    with torch.no_grad():

        prediction = model([tensor])[0]

    return {
        "prediction": prediction,
        "original": original,
        "resized": image_resized
    }