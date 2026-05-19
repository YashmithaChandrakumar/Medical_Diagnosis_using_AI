import streamlit as st
import numpy as np
from PIL import Image
import pickle

IMG_SIZE = (64, 64)

st.title("Medical Diagnosis Project")
st.write("Upload an MRI image.")

st.set_page_config(
    page_title="MRI Brain Tumor Detection",
    page_icon="🧠",
    layout="centered"
)

with open("medical_model.pkl", "rb") as file:
    model = pickle.load(file)

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = image.resize(IMG_SIZE)
    img_array = np.array(img).flatten() / 255.0
    img_array = img_array.reshape(1, -1)

    prediction = model.predict(img_array)[0]

    if prediction == 1:
        st.error("Prediction: Disease Detected")
    else:
        st.success("Prediction: Normal")