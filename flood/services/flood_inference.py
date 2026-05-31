import torch
import cv2
import numpy as np
import os

from PIL import Image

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

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


label_map = {
    1: "no-damage",
    2: "minor-damage",
    3: "major-damage",
    4: "destroyed"
}


MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    "flood",
    "models",
    "final_flood_weights_4.pth"
)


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


def predict_flood_damage(image_path):


    image = cv2.imread(image_path)

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    original = image.copy()


    image = cv2.resize(
        image,
        (256, 256)
    )


    tensor = transform(image).to(device)

    with torch.no_grad():

        prediction = model([tensor])[0]

    boxes = prediction["boxes"].cpu().numpy()

    labels = prediction["labels"].cpu().numpy()

    scores = prediction["scores"].cpu().numpy()

    results = []

    for box, label, score in zip(
        boxes,
        labels,
        scores
    ):

        if score < 0.3:
            continue

        label = int(label)

        if label not in label_map:
            continue

        results.append({
            "label": label_map[label],
            "confidence": float(score),
            "box": box.tolist()
        })

    return results