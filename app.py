
import os
import gdown
import streamlit as st
import tensorflow as tf

MODEL_PATH = "resnet50_model.h5"
FILE_ID = "1LeK_1ij7VPwXynLsKz8Hd03XdtLFktl7"

@st.cache_resource
def load_resnet_model():
    if not os.path.exists(MODEL_PATH):
        url = f"https://drive.google.com/uc?id={FILE_ID}"
        gdown.download(url, MODEL_PATH, quiet=False)

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

model = load_resnet_model()
