import cv2
import numpy as np
import base64
import io
from django.conf import settings
from django.http import JsonResponse
from rest_framework.views import APIView
from rest_framework.response import Response 
from rest_framework.parsers import MultiPartParser
from tensorflow.keras.models import load_model
from PIL import Image
from django.shortcuts import render

# --- (Carga del modelo... sin cambios) ---
MODEL_PATH = settings.BASE_DIR / 'tumor_segmentation_model.h5' 
model = load_model(MODEL_PATH)
IMG_HEIGHT = 256
IMG_WIDTH = 256

# --- (Vista 'home'... sin cambios) ---
def home(request):
    return render(request, 'core/index.html')

# --- (Función cv2_to_base64_png... sin cambios) ---
def cv2_to_base64_png(cv2_img):
    rgb_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_img)
    buffer = io.BytesIO()
    pil_img.save(buffer, format='PNG')
    img_bytes = buffer.getvalue()
    img_base64 = base64.b64encode(img_bytes)
    return "data:image/png;base64," + img_base64.decode('utf-8')


# --- VISTA DE LA API (AQUÍ ESTÁN LOS CAMBIOS) ---
class PredictTumorView(APIView):
    parser_classes = [MultiPartParser]

    def post(self, request, *args, **kwargs):
        
        image_file = request.data.get('image')
        if not image_file:
            return Response({"error": "No se proporcionó ninguna imagen"}, status=400)

        try:
            # 2. Leer la imagen y convertir la original (sin cambios)
            image_bytes = image_file.read()
            np_arr = np.frombuffer(image_bytes, np.uint8)
            original_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            original_img_b64 = cv2_to_base64_png(original_img)
            original_height, original_width = original_img.shape[:2]

            # 3. Pre-procesar y predecir (sin cambios)
            img_resized = cv2.resize(original_img, (IMG_WIDTH, IMG_HEIGHT))
            img_normalized = img_resized / 255.0
            img_batch = np.expand_dims(img_normalized, axis=0)
            predicted_mask = model.predict(img_batch)[0]

            # 4. Post-procesar la máscara (sin cambios)
            threshold = 0.5
            predicted_mask_binary = (predicted_mask > threshold).astype(np.uint8) * 255
            mask_resized = cv2.resize(predicted_mask_binary, (original_width, original_height), 
                                      interpolation=cv2.INTER_NEAREST)

            # --- ¡NUEVO! PASO 4.5: Limpiar la máscara de ruido ---
            # Vamos a eliminar cualquier "isla" de píxeles que sea muy pequeña (ruido)
            
            # 1. Encontrar todos los contornos (islas) en la máscara.
            # Usamos .copy() porque findContours modifica la imagen que le pasas.
            contours, _ = cv2.findContours(mask_resized.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 2. Definir un umbral de área mínima (en píxeles)
            # ¡PUEDES AJUSTAR ESTE NÚMERO!
            # Si 100 sigue mostrando ruido, súbelo a 150 o 200.
            MIN_AREA_THRESHOLD = 100 

            # 3. Crear una nueva máscara limpia (toda negra)
            clean_mask = np.zeros_like(mask_resized)

            # 4. Iterar sobre los contornos y dibujar solo los que sean "suficientemente grandes"
            for cnt in contours:
                if cv2.contourArea(cnt) > MIN_AREA_THRESHOLD:
                    # Este contorno es grande, lo dibujamos en la máscara limpia
                    cv2.drawContours(clean_mask, [cnt], -1, (255), -1) # -1 para rellenar

            # 5. Sobrescribimos la máscara original con la máscara limpia
            mask_resized = clean_mask
            # --- FIN DEL NUEVO PASO ---

            # 5. Aplicar máscara (ahora usa la 'clean_mask')
            if np.sum(mask_resized) == 0:
                final_image = original_img
            else:
                final_image = original_img.copy()
                final_image[mask_resized == 255] = (0, 0, 255) # Color Rojo en BGR
            
            # 6. Convertir y devolver el JSON (sin cambios)
            result_image_b64 = cv2_to_base64_png(final_image)

            response_data = {
                "original_image_b64": original_img_b64,
                "result_image_b64": result_image_b64
            }
            
            return JsonResponse(response_data)

        except Exception as e:
            return Response({"error": f"Error al procesar la imagen: {str(e)}"}, status=500)