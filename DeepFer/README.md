# DeepFER: Facial Emotion Recognition Using Deep Learning

Recognizes 7 emotions (angry, disgust, fear, happy, neutral, sad, surprise) from face images using CNNs and Transfer Learning (MobileNetV2), in real time.

## Files
| File | What it is |
|---|---|
| `DeepFER_Project.ipynb` | Full project notebook (cleaning, 15 charts, hypothesis tests, 3 models, evaluation, explainability) |
| `realtime_webcam.py` | Real-time emotion recognition from the webcam (OpenCV) |
| `app.py` | Streamlit web app: upload a photo or take a camera picture |
| `requirements.txt` | Python packages |

## How to run
1. Put `Face_Emotion_Recognition_Dataset.zip` in Google Drive (MyDrive).
2. Open the notebook in Colab, set **Runtime > Change runtime type > T4 GPU**, then **Run all** (about 30-40 min).
3. Download `deepfer_model.keras` and put it next to the scripts.
4. `pip install -r requirements.txt`
5. `python realtime_webcam.py` (press Q to quit) or `streamlit run app.py`

## Approach
- Cleaning: removed 1,853 duplicate copies (57 with conflicting labels, 510 leaking between train and test) and blank images, leaving 33,975 images.
- Preprocessing: scaling, one-hot labels, augmentation (flip, rotation, zoom, shift), class weights.
- Models: baseline CNN, improved CNN (BatchNorm + Dropout), MobileNetV2 transfer learning plus fine-tuning.
- Metrics: accuracy, macro precision / recall / F1, confusion matrix; occlusion sensitivity for explainability.
