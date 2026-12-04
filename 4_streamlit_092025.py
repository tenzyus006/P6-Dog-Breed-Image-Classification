from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
import streamlit as st
import numpy as np
from PIL import Image
import pandas as pd

# 🔒 Cache the model
@st.cache_resource
def load_resnet_model():
    return load_model("resnet50_model.h5")

model = load_resnet_model()

# 🏷️ Class label mapping
label_map = {
    0: "Irish_terrier",
    1: "Tibetan_terrier",
    2: "boxer"
}

# 🖼️ App title
st.title("🐾 ResNet50 Dog Breed Classifier")

# 📤 File uploader
uploaded_file = st.file_uploader("Upload an image of a dog", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Preprocess
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Predict
    preds = model.predict(img_array)

    # 🧠 Identify predicted class
    predicted_index = np.argmax(preds)
    predicted_label = label_map[predicted_index]
    confidence = preds[0][predicted_index]

    # ✅ Display main result
    st.success(f"Predicted Class: **{predicted_label}**")
    st.info(f"Confidence: {confidence:.2%}")

    # 🔍 Raw output formatting (MOVED INSIDE THE IF BLOCK)
    proba_dict = {
        label_map[i]: float(preds[0][i])
        for i in range(len(preds[0]))
    }

    st.subheader("Raw model output:")

    # Convert to a clean DataFrame table
    df = pd.DataFrame.from_dict(proba_dict, orient='index', columns=["Probability"])

    st.table(df)
