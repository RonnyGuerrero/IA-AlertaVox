import cv2
import numpy as np
import os
import tensorflow as tf

def load_video(path, img_size=(224,224), seq_len=30):
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < seq_len and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, img_size)
        frame = frame / 255.0
        frames.append(frame)
    cap.release()
    # rellenar si el video tiene menos frames
    while len(frames) < seq_len:
        frames.append(np.zeros((img_size[0], img_size[1], 3)))
    return np.array(frames)

# === Dataset de validación ===
dataset_path = "RWF-2000/val"
labels = ["Fight", "NonFight"]

X, y = [], []
for label_idx, label in enumerate(labels):
    folder = os.path.join(dataset_path, label)
    for file in os.listdir(folder):
        if file.endswith(".avi"):
            video_path = os.path.join(folder, file)
            frames = load_video(video_path)
            X.append(frames)
            y.append(label_idx)

X = np.array(X)
y = np.array(y)

print("Shape X:", X.shape)  # (num_videos, 30, 224, 224, 3)
print("Shape y:", y.shape)

# === Cargar modelo y evaluar ===
model = tf.keras.models.load_model("modelo.h5")
loss, acc = model.evaluate(X, tf.keras.utils.to_categorical(y, 2))
print(f"Pérdida: {loss:.4f}, Precisión: {acc:.4f}")
