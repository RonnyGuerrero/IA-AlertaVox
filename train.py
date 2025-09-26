# train.py

import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import TimeDistributed, LSTM, Dense, GlobalAveragePooling2D, Bidirectional
from tensorflow.keras.applications import MobileNetV2
from utils.data_loader import VideoDataGenerator

# Parámetros de entrenamiento
BATCH_SIZE = 4
IMG_HEIGHT, IMG_WIDTH = 224, 224
NUM_FRAMES = 30
EPOCHS = 10

# Preparar generadores de datos (usa VideoDataGenerator para no cargar todo en RAM):contentReference[oaicite:5]{index=5}
train_dir = 'RWF-2000/train'
val_dir   = 'RWF-2000/val'
train_gen = VideoDataGenerator(train_dir, batch_size=BATCH_SIZE,
                               num_frames=NUM_FRAMES, target_size=(IMG_HEIGHT, IMG_WIDTH))
val_gen   = VideoDataGenerator(val_dir, batch_size=BATCH_SIZE,
                               num_frames=NUM_FRAMES, target_size=(IMG_HEIGHT, IMG_WIDTH))

# Construir modelo CNN + BiLSTM
# Entrada: secuencia de NUM_FRAMES frames RGB (224x224x3)
input_shape = (NUM_FRAMES, IMG_HEIGHT, IMG_WIDTH, 3)
inputs = Input(shape=input_shape)

# Base CNN (MobileNetV2 sin capa superior)
base_cnn = MobileNetV2(weights='imagenet', include_top=False,
                       input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))
base_cnn.trainable = False  # Opcional: congelar pesos del CNN

# Aplicar el CNN a cada frame (TimeDistributed):contentReference[oaicite:6]{index=6}
cnn_out = TimeDistributed(base_cnn)(inputs)
# Pooling global por frame
cnn_out = TimeDistributed(GlobalAveragePooling2D())(cnn_out)  # Ahora shape=(batch, frames, features)

# LSTM bidireccional para información temporal
x = Bidirectional(LSTM(64, return_sequences=False, dropout=0.5))(cnn_out)
# Capa final densa para clasificación binaria
outputs = Dense(1, activation='sigmoid')(x)

model = Model(inputs, outputs)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# Entrenamiento
model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)
# Guardar modelo entrenado
model.save('model.h5')
print("Modelo guardado en 'model.h5'")
