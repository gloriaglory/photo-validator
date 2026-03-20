import cv2
import mediapipe as mp
import numpy as np
import os
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from django.conf import settings
from .models import PassportScan
from deepface import DeepFace

BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

MODEL_DIR = os.path.join(settings.BASE_DIR, "models")
DETECTOR_MODEL = os.path.join(MODEL_DIR, "blaze_face_short_range.tflite")
LANDMARKER_MODEL = os.path.join(MODEL_DIR, "face_landmarker.task")

detector = FaceDetector.create_from_options(
    FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=DETECTOR_MODEL),
        min_detection_confidence=0.5,
    )
)

landmarker = FaceLandmarker.create_from_options(
    FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=LANDMARKER_MODEL),
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )
)

def check_blur(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def check_brightness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)

def analyze_passport_photo(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return {"status": "Failed", "message": "Invalid image file."}

    blur_score = check_blur(image)
    brightness = check_brightness(image)
    
    if blur_score < 100:
        return {"status": "Failed", "message": f"Image is too blurry (score: {blur_score:.2f}).", "blur_score": blur_score, "brightness": brightness}
    
    if brightness < 50 or brightness > 220:
        return {"status": "Failed", "message": f"Poor lighting conditions (brightness: {brightness:.2f}).", "blur_score": blur_score, "brightness": brightness}

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    det_result = detector.detect(mp_image)
    if len(det_result.detections) == 0:
        return {"status": "Failed", "message": "No human face detected in the picture.", "blur_score": blur_score, "brightness": brightness}
    if len(det_result.detections) > 1:
        return {"status": "Failed", "message": "Multiple faces detected. Only one face allowed.", "blur_score": blur_score, "brightness": brightness}

    lm_result = landmarker.detect(mp_image)
    if not lm_result.face_landmarks:
        return {"status": "Failed", "message": "Could not identify facial landmarks.", "blur_score": blur_score, "brightness": brightness}

    landmarks = lm_result.face_landmarks[0]
    img_h, img_w = image.shape[:2]

    model_3d = np.array([
        (0.0, 0.0, 0.0), (-225.0, -170.0, -135.0), (225.0, -170.0, -135.0),
        (-150.0, 150.0, -125.0), (150.0, 150.0, -125.0), (0.0, 330.0, -65.0)
    ], dtype=np.float64)

    IDX = [1, 33, 263, 61, 291, 199]
    face_2d = np.array([[landmarks[i].x * img_w, landmarks[i].y * img_h] for i in IDX], dtype=np.float64)

    focal = img_w
    cam = np.array([[focal, 0, img_w / 2], [0, focal, img_h / 2], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    _, rvec, _ = cv2.solvePnP(model_3d, face_2d, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    pitch = round(angles[0], 2)
    yaw = round(angles[1], 2)

    if abs(pitch) > 20 or abs(yaw) > 15:
        return {"status": "Failed", "message": f"Face is not facing forward. Pitch: {pitch}°, Yaw: {yaw}°", "pitch": pitch, "yaw": yaw, "blur_score": blur_score, "brightness": brightness}

    age, gender, race = None, None, None
    try:
        # Crop face using MediaPipe bounding box to avoid DeepFace OpenCV detector confict (segfault fix)
        bbox = det_result.detections[0].bounding_box
        x = max(0, bbox.origin_x)
        y = max(0, bbox.origin_y)
        x_end = min(img_w, x + bbox.width)
        y_end = min(img_h, y + bbox.height)
        face_crop = image[y:y_end, x:x_end]
        
        # We use detector_backend='skip' since we already passed the cropped face
        df_objs = DeepFace.analyze(img_path=face_crop, actions=['age', 'gender', 'race'], enforce_detection=False, detector_backend='skip')
        obj = df_objs[0] if isinstance(df_objs, list) else df_objs
        age = obj.get('age')
        gender_dict = obj.get('gender', {})
        if gender_dict:
            gender = max(gender_dict, key=gender_dict.get)
        race = obj.get('dominant_race')
    except Exception as e:
        print("DeepFace exception:", e)

    return {
        "status": "Passed", 
        "message": "Valid human face facing forward.", 
        "pitch": pitch, 
        "yaw": yaw, 
        "blur_score": blur_score, 
        "brightness": brightness,
        "age": age,
        "gender": gender,
        "race": race
    }

def index(request):
    result = None
    image_url = None
    if request.method == 'POST' and request.FILES.get('document'):
        upload = request.FILES['document']
        fss = FileSystemStorage()
        filename = fss.save(upload.name, upload)
        file_url = fss.url(filename)
        file_path = fss.path(filename)
        
        result = analyze_passport_photo(file_path)
        image_url = file_url
        
        scan = PassportScan.objects.create(
            image=filename,
            status=result.get("status", "Unknown"),
            message=result.get("message", ""),
            pitch=result.get("pitch"),
            yaw=result.get("yaw"),
            blur_score=result.get("blur_score"),
            brightness=result.get("brightness"),
            age=result.get("age"),
            gender=result.get("gender"),
            race=result.get("race")
        )

    scans = PassportScan.objects.all().order_by('-created_at')[:10]
    total_scans = PassportScan.objects.count()
    passed_scans = PassportScan.objects.filter(status='Passed').count()
    failed_scans = PassportScan.objects.filter(status='Failed').count()
    
    context = {
        'result': result,
        'image_url': image_url,
        'scans': scans,
        'total_scans': total_scans,
        'passed_scans': passed_scans,
        'failed_scans': failed_scans,
    }
    return render(request, 'verifier/index.html', context)
