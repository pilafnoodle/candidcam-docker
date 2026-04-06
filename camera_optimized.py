import os, time, datetime
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
os.environ['CUDA_VISIBLE_DEVICES'] = '' 
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pose_features import extract_features
from pose_model import PoseInterestingnessNet

import torch
import numpy as np
from emotion_model import EmotionCNN
import time
from google.cloud import storage

#ripped straight from gcloud documentation
def upload_blob(bucket_name, source_file_name, destination_blob_name):
    storage_client = storage.Client(project='candidcam')
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(destination_blob_name)
    generation_match_precondition = 0
    blob.upload_from_filename(source_file_name, if_generation_match=generation_match_precondition)
    print(
        f"File {source_file_name} uploaded to {destination_blob_name}."
    )

# ── Config ──────────────────────────────────────────────────────────────


POSE_LANDMARKER_PATH = "pose_landmarker.task"
POSE_MODEL_PATH      = "pose_model.pth"
POSE_NORM_PATH       = "pose_norm.npz"
EXPRESSIVE_EMOTIONS  = {"Happy", "Surprise", "Angry"}

EMOTION_MODEL_PATH = "emotion_model_optimized.pth"
EMOTIONS = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]

COLORS = {
    "Angry":    (0, 0, 255),
    "Happy":    (0, 220, 0),
    "Neutral":  (200, 200, 200),
    "Sad":      (255, 100, 0),
    "Surprise": (0, 255, 255),
}


# ── Face Detector ───────────────────────────────────────────────────────
#face_cascade = cv2.CascadeClassifier(
 #   cv2.data.haarcascades + "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
#)
#face_cascade = cv2.CascadeClassifier("/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml")
# This uses the internal path where OpenCV stores its data inside Docker
#face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
# ── Helpers ─────────────────────────────────────────────────────────────

def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pose_model = PoseInterestingnessNet(in_features=24).to(device)
    pose_model.load_state_dict(torch.load(POSE_MODEL_PATH, map_location=device))
    pose_model.eval()

    norm = np.load(POSE_NORM_PATH)
    pose_mean, pose_std = norm["mean"], norm["std"]

    # Emotion model
    emotion_model = EmotionCNN(num_classes=5).to(device)
    emotion_model.load_state_dict(
        torch.load(EMOTION_MODEL_PATH, map_location=device)
    )
    emotion_model.eval()

    # MediaPipe pose landmarker
    base_options = python.BaseOptions(model_asset_path=POSE_LANDMARKER_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
    )
    pose_detector = vision.PoseLandmarker.create_from_options(options)

    # Face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    return device, pose_model, pose_mean, pose_std, emotion_model, pose_detector, face_cascade


device, pose_model, pose_mean, pose_std, emotion_model, pose_detector, face_cascade = load_models()

def preprocess_face(gray_face):
    """Resize, normalize, and convert a grayscale face crop to a tensor."""
    face_resized = cv2.resize(gray_face, (48, 48))
    face_norm = face_resized.astype(np.float32) / 255.0
    face_norm = (face_norm - 0.5) / 0.5            # same Normalize(0.5, 0.5)
    tensor = torch.tensor(face_norm).unsqueeze(0).unsqueeze(0).to(device)
    return tensor


def draw_bar_chart(frame, probs, x, y, bar_w=120, bar_h=12, gap=3):
    """Draw a small probability bar chart next to the face box."""
    for i, (emo, prob) in enumerate(zip(EMOTIONS, probs)):
        by = y + i * (bar_h + gap)
        # background
        cv2.rectangle(frame, (x, by), (x + bar_w, by + bar_h), (50, 50, 50), -1)
        # filled portion
        filled = int(bar_w * prob)
        cv2.rectangle(frame, (x, by), (x + filled, by + bar_h), COLORS[emo], -1)
        # label
        cv2.putText(frame, f"{emo} {prob*100:.0f}%", (x + bar_w + 5, by + bar_h - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)


# ── Main Loop ──────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cap.isOpened():
    print("ERROR: Cannot open webcam.")
    exit()

print("Press 'q' to quit.")

last_process_time = 0
process_interval = 15  # Seconds
processed_frame =  None


while True:
    # 1. ALWAYS read the live feed to keep the buffer empty and window alive
    ret, frame = cap.read()

    if not ret:
        break

    #can only scan once every 15 seconds to avoid crashing
    current_time = time.time()
    if current_time - last_process_time > process_interval:
        print("\n[SCANNING NOW]")
        
        # Flush the buffer: Read 5 quick frames to get the most recent 'fresh' one
        for _ in range(5):
            cap.read()
            
        display_frame = frame.copy()
        gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)    
    
        # Use the exact parameters from your successful barebones script
        faces = face_cascade.detectMultiScale(gray, 1.1, 3)
        
        if len(faces) > 0: #if a face is detected           
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            pose_result = pose_detector.detect(mp_image)

            pose_prob = 0.0
            pose_label = "NO"
            landmarks_arr = None
            if pose_result.pose_landmarks:
                lm_list = pose_result.pose_landmarks[0]
                landmarks_arr = np.array([[p.x, p.y, p.z] for p in lm_list])

            try:
                feat = extract_features(landmarks_arr)
                feat_norm = (feat - pose_mean) / pose_std
                tensor = torch.tensor(feat_norm, dtype=torch.float32).unsqueeze(0).to(device)
                with torch.no_grad():
                    logit = pose_model(tensor)
                    pose_prob = float(torch.sigmoid(logit).item())
                pose_label = "YES" if pose_prob >= INTERESTING_THRESH else "NO"
            except Exception:
                pass

    
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(48, 48))

            emotion = "Neutral"
            emotion_conf = 0.0
            for (fx, fy, fw, fh) in faces:
                face_crop = gray[fy:fy+fh, fx:fx+fw]
            face_resized = cv2.resize(face_crop, (48, 48)).astype(np.float32) / 255.0
            face_norm = (face_resized - 0.5) / 0.5
            tensor = torch.tensor(face_norm).unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = emotion_model(tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                pred_idx = int(np.argmax(probs))
                emotion = EMOTIONS[pred_idx]
                emotion_conf = probs[pred_idx]
                color = COLORS.get(emotion, (255, 255, 255))
    
                break  # first face only

        #  Step 3: Auto-capture decision 
            is_interesting = pose_label == "YES"
            is_expressive  = emotion in EXPRESSIVE_EMOTIONS
            should_capture = is_interesting or is_expressive


            if should_capture:

                filename = f'recognized_faces/{int(time.time() * 1000)}.png'
                cv2.imwrite(filename, display_frame)
                upload_blob('candidcam-images-central',filename,filename)
            #how to immediately delete the image off local after uploading blob ?
            # Terminal Output (One line)
                stats = " | ".join([f"{EMOTIONS[i]}: {probs[i]*100:.1f}%" for i in range(len(EMOTIONS))])
                print(f"[{time.strftime('%H:%M:%S')}] {stats}")
             
                processed_frame = display_frame # Update the snapshot
        else:
            print(f"[{time.strftime('%H:%M:%S')}] Snapshot taken, but no face found.")
            processed_frame = None # Reset so we see live feed until next success

        last_process_time = current_time

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Camera closed.")
