import pandas as pd
import numpy as np
import cv2
import os  # Necesario para escanear archivos
import glob # Necesario para escanear archivos
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dropout, Conv2DTranspose, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import MeanIoU

# --- 1. Definir rutas y tamaños ---
IMG_HEIGHT = 256
IMG_WIDTH = 256
IMG_CHANNELS = 3

# --- CAMBIO IMPORTANTE AQUÍ ---
# Esta es la carpeta DONDE ESTÁN tus datos (el CSV y las carpetas de imágenes)
DATA_BASE_DIR = '/home/pakoff/Descargas/Healthcare AI Datasets/Brain_MRI/' 


# --- 2. Cargar el DataFrame 'brain_df' ---
csv_path = os.path.join(DATA_BASE_DIR, 'data_mask.csv')
print(f"Cargando CSV desde: {csv_path}")
try:
    brain_df = pd.read_csv(csv_path)
except FileNotFoundError:
    print(f"ERROR: No se encontró el archivo data_mask.csv en {DATA_BASE_DIR}")
    exit() # Detiene el script si no encuentra el CSV

print(f"Se encontraron {len(brain_df)} registros en el CSV.")
print(brain_df.head())


# --- 3. Dividir los datos ---
print("Dividiendo datos en entrenamiento y validación...")
train_df, val_df = train_test_split(brain_df, test_size=0.2, random_state=42)


# --- 4. Definir la Arquitectura U-Net ---
def build_unet_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)):
    """
    Construye la arquitectura del modelo U-Net.
    """
    inputs = Input(input_shape)

    # --- Contracción (Encoder) ---
    c1 = Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(inputs)
    c1 = Dropout(0.1)(c1)
    c1 = Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c1)
    p1 = MaxPooling2D((2, 2))(c1)

    c2 = Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p1)
    c2 = Dropout(0.1)(c2)
    c2 = Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c2)
    p2 = MaxPooling2D((2, 2))(c2)

    # --- Bottleneck ---
    b = Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p2)
    b = Dropout(0.2)(b)
    b = Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(b)

    # --- Expansión (Decoder) ---
    u1 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(b)
    u1 = concatenate([u1, c2]) # Conexión "skip"
    c3 = Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u1)
    c3 = Dropout(0.1)(c3)
    c3 = Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c3)

    u2 = Conv2DTranspose(16, (2, 2), strides=(2, 2), padding='same')(c3)
    u2 = concatenate([u2, c1]) # Conexión "skip"
    c4 = Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u2)
    c4 = Dropout(0.1)(c4)
    c4 = Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c4)

    # Capa de salida
    outputs = Conv2D(1, (1, 1), activation='sigmoid')(c4)

    model = Model(inputs=[inputs], outputs=[outputs])
    return model

# Construye el modelo
model = build_unet_model()
print("Resumen del modelo:")
model.summary()


# --- 5. Crear un Generador de Datos ---
def data_generator(df, batch_size=16, augment=False):
    """
    Generador que carga y pre-procesa imágenes y máscaras en lotes.
    """
    while True:
        for start in range(0, len(df), batch_size):
            end = min(start + batch_size, len(df))
            batch_df = df.iloc[start:end]
            
            batch_images = np.zeros((len(batch_df), IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS), dtype=np.float32)
            batch_masks = np.zeros((len(batch_df), IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.float32)

            for i, row in enumerate(batch_df.itertuples()):
                
                # --- CAMBIO IMPORTANTE AQUÍ ---
                # Construimos la ruta absoluta uniendo la base + la ruta relativa del CSV
                img_path_absolute = os.path.join(DATA_BASE_DIR, row.image_path)
                mask_path_absolute = os.path.join(DATA_BASE_DIR, row.mask_path)

                # Cargar imagen
                img = cv2.imread(img_path_absolute)
                
                # Cargar máscara
                mask = cv2.imread(mask_path_absolute, cv2.IMREAD_GRAYSCALE)

                # --- Verificación de errores ---
                if img is None:
                    print(f"\n¡ERROR! No se pudo cargar la imagen: {img_path_absolute}")
                    print("Verifica que esta ruta exista y que el archivo no esté dañado.\n")
                    continue # Salta esta imagen y sigue con la próxima

                if mask is None:
                    print(f"\n¡ERROR! No se pudo cargar la máscara: {mask_path_absolute}")
                    print("Verifica que esta ruta exista y que el archivo no esté dañado.\n")
                    continue # Salta esta máscara y sigue con la próxima

                # --- Ahora sí, hacemos el resize ---
                img_resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                mask_resized = cv2.resize(mask, (IMG_WIDTH, IMG_HEIGHT))
                
                # Normalizar y preparar
                img_normalized = img_resized / 255.0
                mask_normalized = mask_resized / 255.0
                
                batch_images[i] = img_normalized
                batch_masks[i] = np.expand_dims(mask_normalized, axis=-1)
                
            yield batch_images, batch_masks


# --- 6. Compilar el Modelo ---
print("Compilando el modelo...")
model.compile(optimizer=Adam(learning_rate=1e-4), 
              loss='binary_crossentropy', 
              metrics=['accuracy', MeanIoU(num_classes=2, name='mean_iou')])

# --- 7. Definir Callbacks ---
checkpoint = ModelCheckpoint(
    'tumor_segmentation_model.h5', 
    monitor='val_mean_iou',
    save_best_only=True, 
    mode='max',
    verbose=1
)

early_stopping = EarlyStopping(
    monitor='val_mean_iou', 
    patience=10, 
    mode='max',
    verbose=1
)

# --- 8. Entrenar el Modelo ---
BATCH_SIZE = 16
EPOCHS = 50

# Creamos los generadores
train_gen = data_generator(train_df, batch_size=BATCH_SIZE)
val_gen = data_generator(val_df, batch_size=BATCH_SIZE)

# Calculamos los pasos por época
steps_per_epoch = len(train_df) // BATCH_SIZE
validation_steps = len(val_df) // BATCH_SIZE

if steps_per_epoch == 0 or validation_steps == 0:
    print("\nERROR: No hay suficientes datos para los generadores.")
    print(f"Total de datos de entrenamiento: {len(train_df)}, Batch size: {BATCH_SIZE}")
    print(f"Total de datos de validación: {len(val_df)}, Batch size: {BATCH_SIZE}")
    print("Asegúrate de tener más datos que el tamaño del BATCH_SIZE.")
else:
    print("Iniciando entrenamiento...")
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        validation_data=val_gen,
        validation_steps=validation_steps,
        callbacks=[checkpoint, early_stopping]
    )

    print("¡Entrenamiento completado!")
    print("El mejor modelo ha sido guardado como 'tumor_segmentation_model.h5'")