import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions

# Load model
model = MobileNetV2(weights="imagenet")

st.title("🐶 Dog Breed Detection App")
st.write("Upload an image of a dog and the model will predict its breed.")

uploaded_file = st.file_uploader("Upload a dog image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    img = image.resize((224, 224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Prediction
    preds = model.predict(img_array)
    results = decode_predictions(preds, top=3)[0]

    st.subheader("Predicted Dog Breeds:")
    for r in results:
        st.write(f"**{r[1]}** : {r[2]*100:.2f}%")
