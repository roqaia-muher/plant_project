import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import cv2

st.set_page_config(page_title="Plant Doctor", page_icon="🌿")

st.markdown(
    "<h1 style='text-align: center;'> HELLO THERE 😊</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<h2 style='text-align: center;'> Take or apply your plant picture to classify it ! 🪴</h2>",
    unsafe_allow_html=True ) 
#--------------------------------------------------------------------------------------- 

if "show_camera" not in st.session_state:
    st.session_state.show_camera = False

def open_camera():
    st.session_state.show_camera = True

def close_camera():
    st.session_state.show_camera = False

#--------------------------------------------------------------------------------------- 

CLASS_NAMES = [
    "Apple_Apple Scab",
    "Apple_Black Rot",
    "Apple_Cedar Apple Rust",
    "Apple_Healthy",
    "Bell Pepper_Bacterial Spot",
    "Bell Pepper_Healthy",
    "Cherry_Healthy",
    "Cherry_Powdery Mildew",
    "Corn (Maize)_Cercospora Leaf Spot",
    "Corn (Maize)_Common Rust",
    "Corn (Maize)_Healthy",
    "Corn (Maize)_Northern Leaf Blight",
    "Grape_Black Rot",
    "Grape_Esca (Black Measles)",
    "Grape_Healthy",
    "Grape_Leaf Blight",
    "Peach_Bacterial Spot",
    "Peach_Healthy",
    "Potato_Early Blight",
    "Potato_Healthy",
    "Potato_Late Blight",
    "Strawberry_Healthy",
    "Strawberry_Leaf Scorch",
    "Tomato_Bacterial Spot",
    "Tomato_Early Blight",
    "Tomato_Healthy",
    "Tomato_Late Blight",
    "Tomato_Septoria Leaf Spot",
    "Tomato_Yellow Leaf Curl Virus",
]


class SaltPepper(tf.keras.layers.Layer):
    def __init__(self, amount=0.02, **kw):
        super().__init__(**kw)
        self.amount = amount

    def call(self, x, training=None):
        return x

    def get_config(self):
        return {**super().get_config(), "amount": self.amount}

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "the_best_model.keras",
        custom_objects={"SaltPepper": SaltPepper},
        compile=False,
    )

TRAINED_ON_V2 = True 

def preprocess(image):
    img = ImageOps.exif_transpose(Image.open(image)).convert("RGB")
    interp = cv2.INTER_AREA if TRAINED_ON_V2 else cv2.INTER_LINEAR
    img = cv2.resize(np.array(img), (128, 128), interpolation=interp)

    if TRAINED_ON_V2:   # شيل الخلفية زي التدريب
        mask = np.zeros((128, 128), np.uint8)
        cv2.setRNGSeed(42)
        cv2.grabCut(img, mask, (4, 4, 120, 120), np.zeros((1, 65)),
                    np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
        fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        if fg.mean() >= 0.10:
            img = img * fg[..., None]
    return img

def classify(image):
    x = preprocess(image).astype("float32")[None] / 255.0
    probs = load_model().predict(x, verbose=0)[0]
    best = int(probs.argmax())
    return CLASS_NAMES[best], float(probs[best]) * 100

#--------------------------------------------------------------------------------------- 

left, right = st.columns(2)

with left:
    with st.container(border=True, height="stretch"):
        st.markdown("<h1 style='text-align: center;'>🖼️</h1>", unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Upload", type=["jpg", "jpeg", "png"],
            label_visibility="collapsed", on_change=close_camera
        )

with right:
    with st.container(border=True, height="stretch"):
        st.markdown("<h1 style='text-align: center;'>📷</h1>", unsafe_allow_html=True)
        st.button("Open camera", on_click=open_camera, width="stretch")

#--------------------------------------------------------------------------------------- 

if st.session_state.show_camera:
    image = st.camera_input("Take a photo", label_visibility="collapsed")
else:
    image = uploaded
    if image is not None:
        st.image(image, width="stretch")
#--------------------------------------------------------------------------------------- 
if st.button("Classify", type="primary", width="stretch"):
    if image is None:
        st.warning("Please add a photo first")
    else:
        label, confidence = classify(image)
        plant, disease = label.split("_", 1)
        st.subheader(f"Plant: {plant}")
        if disease == "Healthy":
            st.success("Healthy")
        else:
            st.error("Diseased")
            st.write(f"Disease: {disease}")
        st.caption(f"Confidence: {confidence:.1f}%")
