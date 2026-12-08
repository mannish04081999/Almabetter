# DeepFER - real-time emotion recognition from your webcam
# Run:  pip install tensorflow opencv-python numpy   then   python realtime_webcam.py
# Needs deepfer_model.keras (saved by the notebook) in the same folder. Press Q to quit.

import time
import cv2
import numpy as np
from tensorflow import keras

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

model = keras.models.load_model('deepfer_model.keras')
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit('Could not open the webcam.')

while True:
    ok, frame = cap.read()
    if not ok:
        break
    start = time.time()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 1) find faces  2) crop + resize to 48x48  3) predict emotion
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(48, 48))
    for (x, y, w, h) in faces:
        face = cv2.resize(gray[y:y + h, x:x + w], (48, 48)).astype('float32')
        probs = model(face[None, :, :, None], training=False).numpy()[0]
        label = f'{CLASSES[int(np.argmax(probs))]} {np.max(probs):.0%}'
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    fps = 1.0 / max(time.time() - start, 1e-6)
    cv2.putText(frame, f'FPS: {fps:.0f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imshow('DeepFER - press Q to quit', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
