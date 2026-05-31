from django.shortcuts import render
from django.http import JsonResponse
from .services.flood_inference import predict_flood_damage
from django.views.decorators.csrf import csrf_exempt
# Create your views here.

@csrf_exempt
def home(request):
    return render(request, "flood/index.html")



@csrf_exempt
def predict_view(request):

    image = request.FILES["image"]

    path = f"media/{image.name}"

    with open(path, "wb+") as f:
        for chunk in image.chunks():
            f.write(chunk)

    results = predict_flood_damage(path)

    return JsonResponse({
        "predictions": results
    })
    
    
import os
import uuid
import cv2

from django.http import JsonResponse
from django.conf import settings

from .services.flood_model import run_inference
from .services.visualization import create_visualization

@csrf_exempt
def flood_assessment(request):

    if request.method != "POST":
        return JsonResponse({
            "error": "POST only"
        })

    pre_image = request.FILES["pre_image"]
    post_image = request.FILES["post_image"]

    uid = str(uuid.uuid4())

    pre_path = os.path.join(
        settings.MEDIA_ROOT,
        f"{uid}_pre.png"
    )

    post_path = os.path.join(
        settings.MEDIA_ROOT,
        f"{uid}_post.png"
    )

    with open(pre_path, "wb+") as f:
        for chunk in pre_image.chunks():
            f.write(chunk)

    with open(post_path, "wb+") as f:
        for chunk in post_image.chunks():
            f.write(chunk)


    result = run_inference(post_path)

    visualization, counts = create_visualization(
        result["resized"],
        result["prediction"]
    )

    output_name = f"{uid}_result.png"

    output_path = os.path.join(
        settings.MEDIA_ROOT,
        output_name
    )

    visualization_bgr = cv2.cvtColor(
        visualization,
        cv2.COLOR_RGB2BGR
    )

    cv2.imwrite(
        output_path,
        visualization_bgr
    )

    total = sum(counts.values())

    destroyed = counts["destroyed"]

    affected = (
        counts["minor-damage"] +
        counts["major-damage"] +
        counts["destroyed"]
    )

    risk = "LOW"

    if destroyed > 10:
        risk = "CRITICAL"
    elif affected > 5:
        risk = "HIGH"
        
        
    pre_result = run_inference(pre_path)

    pre_visualization, pre_counts = create_visualization(
        pre_result["resized"],
        pre_result["prediction"]
    )

    pre_output_name = f"{uid}_pre_result.png"

    pre_output_path = os.path.join(
        settings.MEDIA_ROOT,
        pre_output_name
    )

    cv2.imwrite(
        pre_output_path,
        cv2.cvtColor(
            pre_visualization,
            cv2.COLOR_RGB2BGR
        )
    )

    post_result = run_inference(post_path)
    
    print(post_result)

    post_visualization, post_counts = create_visualization(
        post_result["resized"],
        post_result["prediction"]
    )

    post_output_name = f"{uid}_post_result.png"

    post_output_path = os.path.join(
        settings.MEDIA_ROOT,
        post_output_name
    )

    cv2.imwrite(
        post_output_path,
        cv2.cvtColor(
            post_visualization,
            cv2.COLOR_RGB2BGR
        )
    )
    

    return JsonResponse({

        "pre_masked_image":
            settings.MEDIA_URL + pre_output_name,

        "post_masked_image":
            settings.MEDIA_URL + post_output_name,

        "stats": {
            "total_buildings": sum(post_counts.values()),
            "undamaged": post_counts["no-damage"],
            "affected":
                post_counts["minor-damage"] +
                post_counts["major-damage"] +
                post_counts["destroyed"],

            "destroyed":
                post_counts["destroyed"],

            "risk": risk,
            "rescue_units":
                (
                    post_counts["destroyed"] * 6
                ) +
                (
                    (
                        post_counts["minor-damage"] +
                        post_counts["major-damage"]
                    ) * 2
                ),

        "water_liters":
            (
                post_counts["destroyed"] * 350
            ) +
            (
                (
                    post_counts["minor-damage"] +
                    post_counts["major-damage"]
                ) * 80
            ),

        "food_packs":
            (
                post_counts["destroyed"] * 70
            ) +
            (
                (
                    post_counts["minor-damage"] +
                    post_counts["major-damage"]
                ) * 15
            )
    }
    })