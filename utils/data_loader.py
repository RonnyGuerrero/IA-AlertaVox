# utils/data_loader.py

import numpy as np
import cv2
import os
from tensorflow.keras.utils import Sequence
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

class VideoDataGenerator(Sequence):
    """
    Generador de datos para videos: carga por lotes secuencias de frames y etiquetas.
    Asume subdirectorios 'Fight' y 'NonFight' dentro de la carpeta dada.
    """
    def __init__(self, directory, batch_size=4, num_frames=30, target_size=(224,224), shuffle=True):
        self.directory = directory
        self.batch_size = batch_size
        self.num_frames = num_frames
        self.target_size = target_size  # (height, width)
        self.shuffle = shuffle
        
        # Lista de rutas de video y etiquetas (0=NonFight, 1=Fight)
        self.video_paths = []
        self.labels = []
        for label, class_name in enumerate(['NonFight','Fight']): 
            class_dir = os.path.join(directory, class_name)
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.avi', '.mp4')):
                    self.video_paths.append(os.path.join(class_dir, fname))
                    self.labels.append(label)
        self.indexes = np.arange(len(self.video_paths))
        if self.shuffle:
            np.random.shuffle(self.indexes)
    
    def __len__(self):
        # Número de batches por época
        return int(np.ceil(len(self.video_paths) / float(self.batch_size)))
    
    def __getitem__(self, idx):
        # Devuelve un batch (X, y) con secuencias de frames y sus etiquetas
        batch_idxs = self.indexes[idx*self.batch_size:(idx+1)*self.batch_size]
        batch_paths = [self.video_paths[i] for i in batch_idxs]
        batch_labels = [self.labels[i] for i in batch_idxs]
        
        batch_frames = []
        for path in batch_paths:
            frames = self._load_video_frames(path)
            batch_frames.append(frames)
        X = np.array(batch_frames)   # Forma: (batch, num_frames, H, W, 3)
        y = np.array(batch_labels)
        return X, y
    
    def on_epoch_end(self):
        # Mezcla los índices después de cada época si corresponde
        if self.shuffle:
            np.random.shuffle(self.indexes)
    
    def _load_video_frames(self, path):
        """
        Lee un video y extrae hasta num_frames frames. Si el video es más corto,
        rellena repitiendo el último frame. Convierte BGR->RGB, redimensiona y aplica preprocess_input.
        """
        cap = cv2.VideoCapture(path)
        frames = []
        while len(frames) < self.num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, self.target_size)
            frames.append(frame.astype(np.float32))
        cap.release()
        # Si no alcanzó num_frames, repetir último frame
        if frames:
            while len(frames) < self.num_frames:
                frames.append(frames[-1])
        # Asegurar longitud exacta
        frames = np.array(frames, dtype=np.float32)
        # Preprocesamiento para MobileNetV2 (scale [-1,1])
        frames = preprocess_input(frames)
        return frames
