import os, time, datetime
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = 'key.json'
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pose_features import extract_features
from pose_model import PoseInterestingnessNet
import torch
import numpy as np
from emotion_model import EmotionCNN
from google.cloud import storage
import sys
import functools
print = functools.partial(print, flush=True)
# ── Upload ───────────────────────────────────────────────────────────────
def upload_blob(bucket_name, source_file_name, destination_blob_name, metadata=None):
    print(f"Attempting to upload {source_file_name}...")
    try:
        # 1. Force a fresh client and set a strict timeout (5 seconds)
        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(destination_blob_name)

        blob.metadata=metadata

        # 2. Add a timeout so it doesn't hang the whole script
        blob.upload_from_filename(source_file_name, timeout=5)
        
        print(f"SUCCESS: Uploaded to {destination_blob_name}")
        
        # 3. Clean up local file only after successful upload
        if os.path.exists(source_file_name):
            os.remove(source_file_name)
            
    except Exception as e:
        # This will now actually tell you WHY it's failing instead of being silent
        print(f" UPLOAD FAILED: {e}")
# ── Config ───────────────────────────────────────────────────────────────
POSE_LANDMARKER_PATH = "pose_landmarker.task"
POSE_MODEL_PATH      = "pose_model.pth"
POSE_NORM_PATH       = "pose_norm.npz"
EMOTION_MODEL_PATH   = "emotion_model_optimized.pth"
EXPRESSIVE_EMOTIONS  = {"Happy", "Surprise", "Angry"}
INTERESTING_THRESH   = 0.005
EMOTIONS = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]

# ── Load Models ──────────────────────────────────────────────────────────
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pose_model = PoseInterestingnessNet(in_features=36).to(device)
    pose_model.load_state_dict(torch.load(POSE_MODEL_PATH, map_location=device))
    pose_model.eval()

    norm = np.load(POSE_NORM_PATH)
    pose_mean, pose_std = norm["mean"], norm["std"]

    emotion_model = EmotionCNN(num_classes=5).to(device)
    emotion_model.load_state_dict(torch.load(EMOTION_MODEL_PATH, map_location=device))
    emotion_model.eval()

    base_options = python.BaseOptions(model_asset_path=POSE_LANDMARKER_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
    )
    pose_detector = vision.PoseLandmarker.create_from_options(options)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    return device, pose_model, pose_mean, pose_std, emotion_model, pose_detector, face_cascade

device, pose_model, pose_mean, pose_std, emotion_model, pose_detector, face_cascade = load_models()

# ── Main Loop ─────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cap.isOpened():
    print("ERROR: Cannot open webcam.")
    exit()

print("Running headless. Press Ctrl+C to quit.")

last_process_time = 0
process_interval  = 5  # seconds
os.makedirs("recognized_faces", exist_ok=True)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()
    if current_time - last_process_time < process_interval:
        continue

    print("\n[SCANNING NOW]")

    # Flush stale buffer frames
    for _ in range(5):
        ret, frame = cap.read()
    if not ret:
        continue

    # ── Safe defaults ────────────────────────────────────────────────────
    pose_label    = "NO"
    emotion       = "Neutral"
    probs         = np.ones(len(EMOTIONS), dtype=np.float32) / len(EMOTIONS)
    should_capture = False

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 3)
    pose_prob = 0.0
    if len(faces) > 0:
        print("face found!")
        # ── Pose ─────────────────────────────────────────────────────────
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pose_result = pose_detector.detect(mp_image)

        if pose_result.pose_landmarks:
            try:
                lm_list      = pose_result.pose_landmarks[0]
                landmarks_arr = np.array([[p.x, p.y, p.z] for p in lm_list])
                feat         = extract_features(landmarks_arr)
                feat_norm    = (feat - pose_mean) / pose_std
                tensor       = torch.tensor(feat_norm, dtype=torch.float32).unsqueeze(0).to(device)

                feat = extract_features(landmarks_arr)
                with torch.no_grad():
                    pose_prob = float(torch.sigmoid(pose_model(tensor)).item())
                pose_label = "YES" if pose_prob >= INTERESTING_THRESH else "NO"
            except Exception as e:
                print(f"[POSE ERROR] {e}")
        
        print(f"pose probability {pose_prob}")

        # ── Emotion ──────────────────────────────────────────────────────
        faces_strict = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(48, 48))
        for (fx, fy, fw, fh) in faces_strict:
            face_crop    = gray[fy:fy+fh, fx:fx+fw]
            face_resized = cv2.resize(face_crop, (48, 48)).astype(np.float32) / 255.0
            face_norm    = (face_resized - 0.5) / 0.5
            tensor       = torch.tensor(face_norm).unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = emotion_model(tensor)
                probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]
            emotion = EMOTIONS[int(np.argmax(probs))]
            break
        if emotion not in EXPRESSIVE_EMOTIONS:
            print("however, no expressive emotion")
              # first face only

        # ── Capture decision ─────────────────────────────────────────────
        should_capture = (pose_label == "YES") or (emotion in EXPRESSIVE_EMOTIONS)

        if should_capture:
            filename = f'recognized_faces/{int(time.time() * 1000)}.png'
            cv2.imwrite(filename, frame)

            metadata= {"pose_interestingness" : str(round(pose_prob, 4)),"emotion":str(emotion)}
            upload_blob('candidcam-images-central', filename, filename, metadata)
            
            if pose_label=="YES":
                print(f"interesting pose detected! :D confidence: {pose_prob}")
            else:
                print(f"no cool pose detected :(( {pose_prob}")                    
            if emotion in EXPRESSIVE_EMOTIONS:
                print("expressive emotion detected!")
            else:
                print("no expressive emotion detected. ")
            stats = " | ".join([f"{EMOTIONS[i]}: {probs[i]*100:.1f}%" for i in range(len(EMOTIONS))])
            print(f"[{time.strftime('%H:%M:%S')}] CAPTURED — {stats}")

    else:
        print(f"[{time.strftime('%H:%M:%S')}] No face detected.")

    last_process_time = current_time

cap.release()
print("Camera closed.")
