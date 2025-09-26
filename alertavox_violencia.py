import cv2
import os
import numpy as np
import tkinter as tk
from tkinter import ttk
from datetime import datetime
from ultralytics import YOLO
from tensorflow.keras.models import load_model
import threading

class AlertaVoxApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AlertaVox - Detección en tiempo real")
        self.root.geometry("1200x700")

        # -----------------------------
        # Modelos
        # -----------------------------
        self.yolo_model = YOLO("yolov8n.pt")  # modelo YOLO
        self.violence_model = load_model("model.h5")  # tu modelo h5

        # Buffer para 30 frames
        self.frame_buffer = []
        self.SEQ_LEN = 30

        # -----------------------------
        # Interfaz
        # -----------------------------
        self.video_label = tk.Label(self.root)
        self.video_label.pack(side="left", padx=10, pady=10)

        self.alerts_frame = ttk.Frame(self.root)
        self.alerts_frame.pack(side="right", fill="y")

        self.alerts_label = ttk.Label(self.alerts_frame, text="Alertas del sistema", font=("Arial", 14))
        self.alerts_label.pack(pady=10)

        self.alerts_list = tk.Listbox(self.alerts_frame, width=50, height=30)
        self.alerts_list.pack(padx=10, pady=10)

        # -----------------------------
        # Iniciar cámara en hilo
        # -----------------------------
        self.cap = cv2.VideoCapture(0)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.video_capture_loop, daemon=True)
        self.thread.start()

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def add_system_alert(self, message, level="info"):
        """ Agregar mensaje al panel """
        now = datetime.now().strftime("%H:%M:%S")
        self.alerts_list.insert(0, f"[{now}] ● {message}")
        print(message)

    def process_yolo(self, frame):
        """ Detección con YOLO """
        results = self.yolo_model(frame, verbose=False)[0]

        for box in results.boxes:
            cls = int(box.cls)
            conf = float(box.conf)

            if cls == 0:  # persona
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(frame, f"Persona {conf:.2f}", (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        return frame

    def process_violence(self, frame):
        """ Detección de violencia con model.h5 """
        frame_resized = cv2.resize(frame, (224,224))
        frame_resized = frame_resized.astype("float32") / 255.0
        self.frame_buffer.append(frame_resized)

        if len(self.frame_buffer) > self.SEQ_LEN:
            self.frame_buffer.pop(0)

        if len(self.frame_buffer) == self.SEQ_LEN:
            clip = np.array(self.frame_buffer, dtype="float32")
            clip = np.expand_dims(clip, axis=0)  # (1,30,224,224,3)

            prob = self.violence_model.predict(clip, verbose=0)[0]

            # Caso sigmoid (1 salida)
            if prob.shape == (1,) or len(prob.shape) == 0:
                violence_prob = float(prob.item())
                violence_pred = 1 if violence_prob >= 0.75 else 0
            # Caso softmax (2 salidas)
            elif len(prob) == 2:
                violence_pred = int(np.argmax(prob))
                violence_prob = float(prob[violence_pred])
            else:
                print(f"[WARN] Salida inesperada: {prob.shape}")
                return frame

            if violence_pred == 1:
                cv2.putText(frame, f"VIOLENCIA DETECTADA {violence_prob:.2f}",
                            (10, frame.shape[0]-20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                self.add_system_alert("⚠️ Violencia detectada en cámara", "error")

        return frame

    def video_capture_loop(self):
        while not self.stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                break

            # YOLO
            frame = self.process_yolo(frame)

            # Violencia
            frame = self.process_violence(frame)

            # Mostrar en Tkinter
            cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(cv2image, (800,600))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imshow("AlertaVox", img)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.cap.release()
        cv2.destroyAllWindows()

    def on_closing(self):
        self.stop_event.set()
        self.root.quit()

if __name__ == "__main__":
    root = tk.Tk()
    app = AlertaVoxApp(root)
    root.mainloop()
