'''this file create the Streamlit web interface for your image-captioning project.
The app will let users upload an image, generate a caption, and view the result.'''


import streamlit as st
from PIL import Image

from src.inference import ImageCaptionPredictor
from src.utils import save_prediction


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="VisionAI Studio",
    page_icon="👁️",
    layout="wide"
)


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 15% 10%, #172554 0%, transparent 35%),
        radial-gradient(circle at 85% 90%, #312e81 0%, transparent 35%),
        #080d1b;
    color: #f8fafc;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    color: #ffffff;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #a5b4fc;
    font-size: 16px;
    margin-bottom: 35px;
}

.result-card {
    background: rgba(30, 41, 59, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 16px;
    padding: 24px;
    margin-top: 20px;
}

.caption-text {
    font-size: 21px;
    font-weight: 600;
    color: #e0e7ff;
    line-height: 1.6;
}

.stButton > button {
    width: 100%;
    border-radius: 10px;
    border: none;
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white;
    font-weight: 700;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD MODEL
# ============================================================

@st.cache_resource
def load_predictor():

    return ImageCaptionPredictor()


# ============================================================
# 4. HEADER
# ============================================================

st.markdown(
    '<div class="main-title">VisionAI Studio</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'See Beyond Pixels · AI-Powered Image Captioning'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 5. IMAGE UPLOAD
# ============================================================

st.markdown("### Upload an image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"]
)


# ============================================================
# 6. DISPLAY IMAGE AND GENERATE CAPTION
# ============================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    left_column, right_column = st.columns(
        [1, 1],
        gap="large"
    )

    with left_column:

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    with right_column:

        st.markdown("### Generate a caption")

        if st.button("Generate Caption"):

            try:

                with st.spinner("Analyzing image and generating caption..."):

                    predictor = load_predictor()

                    caption = predictor.generate_caption(image)

                st.markdown(
                    '<div class="result-card">'
                    '<p style="color:#a5b4fc;">GENERATED CAPTION</p>'
                    f'<div class="caption-text">{caption}</div>'
                    '</div>',
                    unsafe_allow_html=True
                )

                save_prediction(
                    image,
                    caption,
                    uploaded_file.name
                )

                st.success("Caption generated successfully!")

            except Exception as error:

                st.error(f"Something went wrong: {error}")

else:

    st.info("Upload an image to get started.")


# ============================================================
# 7. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    "<center style='color:#94a3b8;'>"
    "VisionAI Studio | ViT + Transformer Image Captioning"
    "</center>",
    unsafe_allow_html=True
)
