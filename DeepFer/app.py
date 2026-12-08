# DeepFER - simple web app (upload a photo or take a camera picture)
# Run:  pip install -r requirements.txt   then   streamlit run app.py

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']


@st.cache_resource
def load():
    model = keras.models.load_model('deepfer_model.keras')
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    return model, detector


st.title('DeepFER - Facial Emotion Recognition')
model, detector = load()

source = st.radio('Image source', ['Upload a photo', 'Use camera'])
file = st.file_uploader('Face image', type=['jpg', 'jpeg', 'png']) if source == 'Upload a photo' \
    else st.camera_input('Take a picture')

if file is not None:
    gray = np.array(Image.open(file).convert('L'))
    faces = detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        # no face found (e.g. an already-cropped face) - use the whole image
        faces = [(0, 0, gray.shape[1], gray.shape[0])]
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])   # biggest face
    face = cv2.resize(gray[y:y + h, x:x + w], (48, 48)).astype('float32')
    probs = model(face[None, :, :, None], training=False).numpy()[0]

    col1, col2 = st.columns(2)
    col1.image(face.astype('uint8'), caption='Face given to the model', width=150)
    col2.metric('Predicted emotion', CLASSES[int(np.argmax(probs))], f'{np.max(probs):.0%} confidence')
    st.bar_chart({c: float(p) for c, p in zip(CLASSES, probs)})
