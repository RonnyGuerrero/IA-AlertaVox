import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

# ---------------------------
# CONFIGURACIÓN
# ---------------------------
IMG_SIZE = (224,224)
SEQ_LEN = 30
VAL_DIR = "RWF-2000/val"   # 👈 cambia si es necesario
LABELS = ["Fight", "NonFight"]

# ---------------------------
# FUNCIONES AUXILIARES
# ---------------------------
def load_video(path, img_size=(224,224), seq_len=30):
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < seq_len and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, img_size)
        frame = frame.astype("float32") / 255.0
        frames.append(frame)
    cap.release()
    while len(frames) < seq_len:
        frames.append(np.zeros((img_size[0], img_size[1], 3), dtype="float32"))
    return np.array(frames, dtype="float32")

def video_generator(folder, labels, img_size, seq_len):
    for label_idx, label in enumerate(labels):
        path = os.path.join(folder, label)
        for file in os.listdir(path):
            if file.endswith(".avi"):
                video_path = os.path.join(path, file)
                frames = load_video(video_path, img_size, seq_len)
                frames = np.expand_dims(frames, axis=0)  # (1, 30, 224, 224, 3)
                yield frames, label_idx

# ---------------------------
# CARGAR MODELO
# ---------------------------
model = load_model("model.h5")

y_true, y_pred, y_prob = [], [], []

# ---------------------------
# PREDICCIONES
# ---------------------------
for X, y in video_generator(VAL_DIR, LABELS, IMG_SIZE, SEQ_LEN):
    probs = model.predict(X, verbose=0)[0]

    # Caso 1: modelo binario con sigmoid (salida [p])
    if probs.shape == (1,):
        prob = float(probs.item())   # extraer el número
        pred = 1 if prob >= 0.5 else 0

    # Caso 2: modelo con softmax (dos salidas: [p_Fight, p_NonFight])
    elif len(probs) == 2:
        prob = float(probs[1])  # prob de clase "NonFight"
        pred = int(np.argmax(probs))

    else:
        raise ValueError(f"Forma de salida inesperada: {probs.shape}")

    y_true.append(y)
    y_pred.append(pred)
    y_prob.append(prob)

    print(f"True: {LABELS[y]}, Pred: {LABELS[pred]} (Prob NonFight: {prob:.2f})")

# ---------------------------
# MATRIZ DE CONFUSIÓN
# ---------------------------
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()

# ---------------------------
# REPORTE DE CLASIFICACIÓN
# ---------------------------
print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=LABELS))

# ---------------------------
# CURVA ROC
# ---------------------------
if len(set(y_true)) > 1:  # evitar error si hay solo una clase
    fpr, tpr, _ = roc_curve(y_true, y_prob, pos_label=1)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, color="blue", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.show()
else:
    print("⚠️ No se puede calcular ROC: solo hay una clase en y_true.")
