from flask import Flask, render_template, request, jsonify, url_for
import os
import numpy as np
import rasterio
from tensorflow.keras.models import load_model
from tensorflow.image import resize
from PIL import Image

# --- App setup ---
app = Flask(__name__, static_folder='static', template_folder='templates')

# Paths for runtime folders
app.config['UPLOAD_FOLDER'] = os.path.join(app.root_path, 'uploads')
app.config['OUTPUT_FOLDER'] = os.path.join(app.root_path, 'static', 'outputs')
app.config['IMAGES_FOLDER'] = os.path.join(app.root_path, 'static', 'images')

# Ensure runtime folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
os.makedirs(app.config['IMAGES_FOLDER'], exist_ok=True)

# --- Load Model ---
MODEL_PATH = os.path.join(app.root_path, "Model", "model.h5")
try:
    model = load_model(MODEL_PATH, compile=False)
    print("✅ Model loaded successfully")
except Exception as e:
    model = None
    print("❌ Model failed to load:", str(e))





# --- Normalization helper ---
def normalize(array):
    array = array.astype(float)
    if array.max() == array.min():
        return np.zeros_like(array)   # avoid divide by zero
    return (array - array.min()) / (array.max() - array.min())

# --- Preprocess function ---
def preprocess_image(filepath, target_size=(128, 128)):
    with rasterio.open(filepath) as src:
        img = src.read()  # shape: (channels, H, W)
        img = np.transpose(img, (1, 2, 0))  # (H, W, C)

    # Resize (keeps channel dimension)
    img = resize(img, target_size).numpy()

    # Normalize each channel separately
    for c in range(img.shape[-1]):  # loop over channels
        img[..., c] = normalize(img[..., c])

    # Add batch dimension
    img = np.expand_dims(img.astype(np.float32), axis=0)  # (1, H, W, C)
    return img

# --- Routes ---
@app.route('/')
def home():
    project = {
        "title": "Satellite Water Segmentation (U-Net)",
        "summary": "U-Net model trained to detect water pixels in multispectral satellite images. This site hosts project documentation and a model testing UI."
    }

    dataset_description = (
        "Add dataset source, acquisition dates, preprocessing steps, coordinate system, and any notes here."
    )
    channels = [
        {"name": "Channel 1", "desc": "e.g. Blue — (placeholder)"},
        {"name": "Channel 2", "desc": "Green — (placeholder)"},
        {"name": "Channel 3", "desc": "Red — (placeholder)"},
        {"name": "Channel 4", "desc": "NIR — (placeholder)"},
    ]

    # Build gallery
    gallery = []
    try:
        for fname in sorted(os.listdir(app.config['IMAGES_FOLDER'])):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp', '.gif')):
                gallery.append(url_for('static', filename=f'images/{fname}'))
    except Exception:
        gallery = []

    return render_template(
        'main.html',
        project=project,
        dataset_description=dataset_description,
        channels=channels,
        gallery=gallery
    )


@app.route('/model')
def model_page():
    return render_template('model.html')

import tifffile as tiff

def normalize(array):
    array = array.astype(float)
    if array.max() == array.min():
        return np.zeros_like(array)
    return (array - array.min()) / (array.max() - array.min())


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    try:
        # --- Preprocess and predict ---
        img = preprocess_image(filepath, target_size=(128, 128))
        preds = model.predict(img)

        # Assume single-channel mask output
        mask = (preds[0, :, :, 0] > 0.5).astype(np.uint8)

        # Save mask as PNG
        mask_path = os.path.join(app.config['OUTPUT_FOLDER'], "mask.png")
        Image.fromarray(mask * 255).save(mask_path)

        # --- Create preview image same as display_image_and_mask ---
        preview_path = os.path.join(app.config['OUTPUT_FOLDER'], "preview.png")
        try:
            img_tif = tiff.imread(filepath)

            # Pick bands (Red=3, Green=2, Blue=1) → indexing from 0
            r = normalize(img_tif[:, :, 3])
            g = normalize(img_tif[:, :, 2])
            b = normalize(img_tif[:, :, 1])

            rgb = np.dstack((r, g, b))
            rgb = (rgb * 255).astype(np.uint8)

            Image.fromarray(rgb).save(preview_path)
        except Exception as conv_err:
            # fallback: open with PIL if not multiband
            Image.open(filepath).convert("RGB").save(preview_path)

        return jsonify({
            "mask_url": url_for('static', filename="outputs/mask.png", _external=True),
            "preview_url": url_for('static', filename="outputs/preview.png", _external=True)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- Run App ---
if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
