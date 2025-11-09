document.addEventListener('DOMContentLoaded', () => {

    const form = document.getElementById('uploadForm');
    const imageInput = document.getElementById('imageInput');
    const uploadButton = document.getElementById('uploadButton');
    const loadingDiv = document.getElementById('loading');
    const errorDiv = document.getElementById('error');
    const resultsDiv = document.getElementById('results');
    
    // Volvemos a necesitar previewImage
    const previewImage = document.getElementById('previewImage'); 
    const resultImage = document.getElementById('resultImage');

    const API_URL = '/api/predict/';

    // Limpia las imágenes cuando se selecciona un nuevo archivo
    imageInput.addEventListener('change', () => {
        previewImage.src = "";
        resultImage.src = ""; 
        resultsDiv.classList.add('hidden');
    });

    form.addEventListener('submit', async (e) => {
        e.preventDefault(); 
        const file = imageInput.files[0];
        if (!file) {
            showError("Por favor, selecciona un archivo primero.");
            return;
        }

        setLoading(true);
        const formData = new FormData();
        formData.append('image', file); 

        try {
            const response = await fetch(API_URL, {
                method: 'POST',
                body: formData,
            });

            // --- CAMBIO AQUÍ: Ahora esperamos JSON, no un blob ---
            const data = await response.json();

            if (!response.ok) {
                // Si la respuesta es JSON (ej. 400 o 500), 'data' contendrá el error
                throw new Error(data.error || `Error ${response.status}`);
            }

            // --- CAMBIO AQUÍ: Usamos los datos base64 ---
            // El navegador SÍ sabe mostrar 'data:image/png;base64,...'
            previewImage.src = data.original_image_b64;
            resultImage.src = data.result_image_b64;
            
            resultsDiv.classList.remove('hidden');

        } catch (err) {
            showError(err.message);
        } finally {
            setLoading(false);
        }
    });

    // --- (Funciones setLoading y showError sin cambios) ---
    function setLoading(isLoading) {
        if (isLoading) {
            loadingDiv.classList.remove('hidden');
            errorDiv.classList.add('hidden');
            uploadButton.disabled = true;
            uploadButton.textContent = "Analizando...";
        } else {
            loadingDiv.classList.add('hidden');
            uploadButton.disabled = false;
            uploadButton.textContent = "Analizar Imagen";
        }
    }

    function showError(message) {
        errorDiv.textContent = message;
        errorDiv.classList.remove('hidden');
        resultsDiv.classList.add('hidden'); 
    }
});