# predict.py

import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

def load_video_frames(path, num_frames=30, target_size=(224,224)):
    """
    Lee un video de 'path' y extrae hasta num_frames frames (igualmente al generador).
    Retorna un array de forma (1, num_frames, H, W, 3) listo para predecir.
    """
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, target_size)
        frames.append(frame.astype(np.float32))
    cap.release()
    if frames:
        while len(frames) < num_frames:
            frames.append(frames[-1])
    x = np.array(frames, dtype=np.float32)
    x = preprocess_input(x)             # Normalizar como en entrenamiento
    x = np.expand_dims(x, axis=0)       # Agregar dimensión batch
    return x

if __name__ == "__main__":
    model = load_model('model.h5')      # Cargar modelo entrenado
    video_path = 'ruta/a/video_test.avi'
    print("Cargando video:", video_path)
    frames = load_video_frames(video_path, num_frames=30, target_size=(224,224))
    pred = model.predict(frames)[0,0]
    label = "Violencia" if pred > 0.5 else "NoViolencia"
    print("Predicción:", label)
