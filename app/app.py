
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from pathlib import Path
import pandas as pd

# ==================================
# Configuration
# ==================================

st.set_page_config(
    page_title="CNN Image Classifier",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "cifar10_cnn_final.keras"
CLASSES_PATH = BASE_DIR / "models" / "class_names.json"


# ==================================
# Load Model
# ==================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


@st.cache_data
def load_classes():

    with open(CLASSES_PATH, "r") as file:
        return json.load(file)


# ==================================
# Main Interface
# ==================================

st.title("🧠 CNN Image Classification")
st.subheader("Deep Learning with TensorFlow / Keras")

st.write(
    "Upload an image and let the CNN model "
    "predict its category."
)

try:
    model = load_model()
    class_names = load_classes()

except Exception as error:
    st.error(f"Loading Error: {error}")
    st.stop()


# ==================================
# Image Upload
# ==================================

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            image,
            caption="Uploaded Image",
            width="stretch"
        )

    with col2:

        st.write("### Image Information")

        st.write("Original Size:", image.size)

        if st.button(
            "Classify Image",
            type="primary",
            use_container_width=True
        ):

            # Resize image
            resized_image = image.resize((32, 32))

            # Convert to NumPy
            image_array = np.asarray(
                resized_image,
                dtype=np.uint8
            )

            # Add batch dimension
            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # Generate prediction
            probabilities = model.predict(
                image_array,
                verbose=0
            )[0]

            # Get top 3 predictions
            top_indices = np.argsort(
                probabilities
            )[::-1][:3]

            best_index = top_indices[0]

            st.success(
                f"Prediction: {class_names[best_index]}"
            )

            st.metric(
                "Confidence",
                f"{probabilities[best_index] * 100:.2f}%"
            )

            # Display predictions
            results = pd.DataFrame({
                "Class": [
                    class_names[index]
                    for index in top_indices
                ],
                "Confidence (%)": [
                    probabilities[index] * 100
                    for index in top_indices
                ]
            })

            st.write("### Top 3 Predictions")

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )

            st.bar_chart(
                results.set_index("Class")
            )

st.divider()

st.caption(
    "CNN Image Classification | TensorFlow & Keras"
)
