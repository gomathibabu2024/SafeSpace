import cv2
import requests
import numpy as np
from ultralytics import YOLO
from deepface import DeepFace
import config

# Load YOLO model for weapon detection
weapon_model = YOLO("models/best_model.pt")
CLASS_NAMES = ["knife", "gun"]
CONFIDENCE_THRESHOLD = 0.4

# Load face and gender detection models
faceProto = "models/opencv_face_detector.pbtxt"
faceModel = "models/opencv_face_detector_uint8.pb"
genderProto = "models/gender_deploy.prototxt"
genderModel = "models/gender_net.caffemodel"

MODEL_MEAN_VALUES = (78.426, 87.769, 114.896)
genderList = ['Male', 'Female']

faceNet = cv2.dnn.readNet(faceModel, faceProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)

# Pushover Notification Function
def send_pushover_alert():
    url = "https://api.pushover.net/1/messages.json"
    data = {
        "token": config.PUSHOVER_API_TOKEN,
        "user": config.PUSHOVER_USER_KEY,
        "title": "⚠️ URGENT ALERT: WEAPON DETECTED ⚠️",
        "message": "A weapon has been detected in the surveillance area. Immediate action is required.",
        "device": "all"
    }
    response = requests.post(url, data=data)
    print(f"Pushover Response: {response.status_code}, {response.text}")

# Face Detection & Gender Classification
def highlightFace(net, frame, conf_threshold=0.6):
    frameHeight, frameWidth = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], swapRB=False, crop=False)
    net.setInput(blob)
    detections = net.forward()
    faceBoxes = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * frameWidth)
            y1 = int(detections[0, 0, i, 4] * frameHeight)
            x2 = int(detections[0, 0, i, 5] * frameWidth)
            y2 = int(detections[0, 0, i, 6] * frameHeight)
            faceBoxes.append([x1, y1, x2, y2])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return faceBoxes

def detect_faces_and_gender(frame):
    padding = 40
    faceBoxes = highlightFace(faceNet, frame)

    for faceBox in faceBoxes:
        x1, y1, x2, y2 = faceBox
        face = frame[max(0, y1 - padding): min(y2 + padding, frame.shape[0] - 1),
                     max(0, x1 - padding): min(x2 + padding, frame.shape[1] - 1)]

        if face.shape[0] == 0 or face.shape[1] == 0:
            continue

        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False, crop=False)
        genderNet.setInput(blob)
        genderPreds = genderNet.forward()
        gender_cv = genderList[genderPreds[0].argmax()]

        # DeepFace gender
        deepface_result = DeepFace.analyze(face, actions=['gender'], enforce_detection=False)
        # gender_df = deepface_result[0]['dominant_gender']

        # label = f"{gender_cv}/{gender_df}"
        label = f"{gender_cv}"
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    return frame

# Weapon Detection
def detect_weapons(frame):
    results = weapon_model(frame)

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if confidence >= CONFIDENCE_THRESHOLD and CLASS_NAMES[cls_id] in ["knife", "gun"]:
                label = f"{CLASS_NAMES[cls_id]}: {confidence:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                send_pushover_alert()

    return frame

# Open Webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = detect_weapons(frame)
    frame = detect_faces_and_gender(frame)

    cv2.imshow("Surveillance Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
import cv2
import requests
import numpy as np
from ultralytics import YOLO
from deepface import DeepFace
import config

# Load YOLO model for weapon detection
weapon_model = YOLO("models/best_model.pt")
CLASS_NAMES = ["knife", "gun"]
CONFIDENCE_THRESHOLD = 0.4

# Load face and gender detection models
faceProto = "models/opencv_face_detector.pbtxt"
faceModel = "models/opencv_face_detector_uint8.pb"
genderProto = "models/gender_deploy.prototxt"
genderModel = "models/gender_net.caffemodel"

MODEL_MEAN_VALUES = (78.426, 87.769, 114.896)
genderList = ['Male', 'Female']

faceNet = cv2.dnn.readNet(faceModel, faceProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)

# Pushover Notification Function
def send_pushover_alert():
    url = "https://api.pushover.net/1/messages.json"
    data = {
        "token": config.PUSHOVER_API_TOKEN,
        "user": config.PUSHOVER_USER_KEY,
        "title": "⚠️ URGENT ALERT: WEAPON DETECTED ⚠️",
        "message": "A weapon has been detected in the surveillance area. Immediate action is required.",
        "device": "all"
    }
    response = requests.post(url, data=data)
    print(f"Pushover Response: {response.status_code}, {response.text}")

# Face Detection & Gender Classification
def highlightFace(net, frame, conf_threshold=0.6):
    frameHeight, frameWidth = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], swapRB=False, crop=False)
    net.setInput(blob)
    detections = net.forward()
    faceBoxes = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * frameWidth)
            y1 = int(detections[0, 0, i, 4] * frameHeight)
            x2 = int(detections[0, 0, i, 5] * frameWidth)
            y2 = int(detections[0, 0, i, 6] * frameHeight)
            faceBoxes.append([x1, y1, x2, y2])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return faceBoxes

def detect_faces_and_gender(frame):
    padding = 40
    faceBoxes = highlightFace(faceNet, frame)

    for faceBox in faceBoxes:
        x1, y1, x2, y2 = faceBox
        face = frame[max(0, y1 - padding): min(y2 + padding, frame.shape[0] - 1),
                     max(0, x1 - padding): min(x2 + padding, frame.shape[1] - 1)]

        if face.shape[0] == 0 or face.shape[1] == 0:
            continue

        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False, crop=False)
        genderNet.setInput(blob)
        genderPreds = genderNet.forward()
        gender_cv = genderList[genderPreds[0].argmax()]

        # DeepFace gender
        deepface_result = DeepFace.analyze(face, actions=['gender'], enforce_detection=False)
        # gender_df = deepface_result[0]['dominant_gender']

        # label = f"{gender_cv}/{gender_df}"
        label = f"{gender_cv}"
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    return frame

# Weapon Detection
def detect_weapons(frame):
    results = weapon_model(frame)

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if confidence >= CONFIDENCE_THRESHOLD and CLASS_NAMES[cls_id] in ["knife", "gun"]:
                label = f"{CLASS_NAMES[cls_id]}: {confidence:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                send_pushover_alert()

    return frame

# Open Webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = detect_weapons(frame)
    frame = detect_faces_and_gender(frame)

    cv2.imshow("Surveillance Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
