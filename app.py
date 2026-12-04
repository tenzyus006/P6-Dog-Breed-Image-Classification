import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image
import pandas as pd

# ============================================
# 1. PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="ResNet50 Dog Breed Classifier",
    page_icon="🐾",
    layout="centered"
)

st.title("🐾 ResNet50 Dog Breed Classifier")
st.write("Upload a dog image to predict its breed using a trained ResNet50 model.")

# ============================================
# 2. LOAD TRAINED MODEL
# ============================================

@st.cache_resource
def load_resnet_model():
    return tf.keras.models.load_model(
        "resnet50_model.h5",
        compile=False
    )

try:
    model = load_resnet_model()
    st.success("ResNet50 model loaded successfully.")
except Exception as e:
    st.error(f"Unable to load the model: {e}")
    st.stop()

# ============================================
# 3. CLASS LABELS
# ============================================

label_map = {
    0: "Irish Terrier",
    1: "Tibetan Terrier",
    2: "Boxer"
}

# ============================================
# 4. IMAGE UPLOAD
# ============================================

uploaded_file = st.file_uploader(
    "Upload an image of a dog",
    type=["jpg", "jpeg", "png"]
)

# ============================================
# 5. IMAGE PREPROCESSING AND PREDICTION
# ============================================

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")

    st.image(
        img,
        caption="Uploaded Dog Image",
        use_container_width=True
    )

    # Resize image to match model input
    img = img.resize((224, 224))

    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    # Preprocessing is already included inside the saved model
    predictions = model.predict(img_array)

    # ========================================
    # 6. DISPLAY PREDICTION
    # ========================================

    predicted_index = int(np.argmax(predictions[0]))
    predicted_label = label_map[predicted_index]
    confidence = float(predictions[0][predicted_index])

    st.subheader("Prediction Result")

    st.success(f"Predicted Breed: {predicted_label}")
    st.info(f"Confidence: {confidence:.2%}")

    # ========================================
    # 7. DISPLAY CLASS PROBABILITIES
    # ========================================

    st.subheader("Class Probabilities")

    probability_df = pd.DataFrame({
        "Dog Breed": list(label_map.values()),
        "Probability": predictions[0]
    })

    probability_df["Probability"] = probability_df["Probability"].map(
        lambda x: f"{x:.2%}"
    )

    st.dataframe(
        probability_df,
        hide_index=True,
        use_container_width=True
    )
