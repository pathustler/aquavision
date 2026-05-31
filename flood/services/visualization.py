import cv2
import numpy as np

label_colors = {
    1: (20, 123, 61),       
    2: (255, 165, 0),    
    3: (255, 0, 0),    
    4: (255, 0, 0),      
}

label_names = {
    1: "no-damage",
    2: "minor-damage",
    3: "major-damage",
    4: "destroyed"
}


def create_visualization(image, prediction):

    labels = prediction["labels"].cpu().numpy()

    scores = prediction["scores"].cpu().numpy()

    masks = prediction["masks"].cpu().numpy()

    output = image.copy()

    counts = {
        "no-damage": 0,
        "minor-damage": 0,
        "major-damage": 0,
        "destroyed": 0
    }

    black_overlay = np.zeros_like(output)

    output = cv2.addWeighted(
        output,
        0.5,
        black_overlay,
        0.5,
        0
    )


    overlay = output.copy()

    for label, score, mask in zip(
        labels,
        scores,
        masks
    ):

        if score < 0.4:
            continue

        label = int(label)

        if label not in label_names:
            continue

        counts[label_names[label]] += 1

        color = label_colors[label]

        binary_mask = mask[0] > 0.5

        overlay[binary_mask] = color

    counts["destroyed"] += counts["major-damage"]

    output = cv2.addWeighted(
        output,
        1.0,
        overlay,
        0.45,
        0
    )

    return output, counts