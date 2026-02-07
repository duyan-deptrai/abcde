
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

st.set_page_config(page_title="Human Detection AI", page_icon="🧠")

st.title("🧠 AI PHÂN BIỆT NGƯỜI / KHÔNG PHẢI NGƯỜI")

model = tf.keras.models.load_model("human_classifier.h5")

img_file = st.file_uploader("📤 Upload ảnh", type=["jpg","png","jpeg"])

if img_file:
    img = Image.open(img_file).convert("RGB").resize((128,128))
    st.image(img, width=300)

    x = np.expand_dims(np.array(img), axis=0)
    x = preprocess_input(x)

    pred = model.predict(x)[0][0]

    if pred < 0.1:
        st.success(f"✅ CON NGƯỜI ({1-pred:.2f})")
    else:
        st.error(f"❌ KHÔNG PHẢI CON NGƯỜI ({pred:.2f})")
