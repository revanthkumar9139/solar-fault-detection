

import streamlit as st
import numpy as np
from PIL import Image

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# =========================================
# LOAD MODEL
# =========================================

model = load_model('advanced_solar_model.h5')

# =========================================
# CLASS NAMES
# =========================================

class_names = [
    'Bird-drop',
    'Clean',
    'Dusty',
    'Electrical-damage',
    'Physical-Damage',
    'Snow-Covered'
]

# =========================================
# PAGE TITLE
# =========================================

st.set_page_config(page_title="Solar Fault Detection")

st.title("Solar Panel Fault Detection AI")

st.write("Upload a solar panel image for prediction")

# =========================================
# FILE UPLOADER
# =========================================

uploaded_file = st.file_uploader(
    "Choose Image",
    type=['jpg', 'jpeg', 'png']
)

# =========================================
# PREDICTION
# =========================================

if uploaded_file is not None:

    # Open Image
    img = Image.open(uploaded_file)

    st.image(
        img,
        caption='Uploaded Image',
        use_container_width=True
    )

    # Resize Image
    img = img.resize((224,224))

    # Convert to Array
    img_array = img_to_array(img)

    # Normalize
    img_array = img_array / 255.0

    # Expand Dimensions
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)

    predicted_index = np.argmax(prediction)

    predicted_class = class_names[predicted_index]

    confidence = np.max(prediction) * 100

    # =========================================
    # SHOW RESULTS
    # =========================================

    st.success(f"Prediction: {predicted_class}")

    st.info(f"Confidence: {confidence:.2f}%")

    st.subheader("Class Probabilities")

    for i in range(len(class_names)):

        st.write(
            f"{class_names[i]} : "
            f"{prediction[0][i]*100:.2f}%"
        )

