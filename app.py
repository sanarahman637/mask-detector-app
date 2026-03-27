import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# Load trained model
model = load_model("mask_detector.h5")
labels = ["Mask", "No Mask"]

# Page config
st.set_page_config(
    page_title="Mask Detector", 
    page_icon="😷", 
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
}
[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e3c72 0%, #2a5298 100%);
    padding: 2rem 1rem;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.stButton > button {
    background: linear-gradient(90deg, #00d2ff 0%, #3a47d5 100%);
    color: white;
    border: none;
    padding: 0.5rem 2rem;
    font-weight: bold;
    border-radius: 10px;
    transition: all 0.3s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(0,0,0,0.3);
}
.css-1kyxreq {
    background: rgba(255,255,255,0.1);
    border-radius: 10px;
    padding: 1rem;
}
h1 {
    text-align: center;
    background: linear-gradient(120deg, #f6d365 0%, #fda085 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 3rem !important;
    margin-bottom: 1rem !important;
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("# 😷 Mask Detector")
    st.markdown("---")
    
    st.markdown("### ℹ️ About This App")
    st.markdown("""
    This application uses **Deep Learning** to detect whether a person is wearing a mask or not.
    
    **Features:**
    - 📸 Upload images for detection
    - 🎥 Real-time webcam detection
    - 🎯 High accuracy predictions
    - ⚡ Fast and efficient
    
    **How it works:**
    1. Upload an image or use webcam
    2. AI model processes the image
    3. Get instant prediction with confidence score
    
    **Model Details:**
    - Architecture: CNN
    - Input Size: 224x224 pixels
    - Classes: Mask / No Mask
    """)
    
    st.markdown("---")
    
    st.markdown("### 📊 Statistics")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Model Accuracy", "95%")
    with col2:
        st.metric("Response Time", "< 0.5s")
    
    
    st.markdown("---")
    
    st.markdown("### 💡 Tips")
    st.info("""
    - Ensure good lighting for better results
    - Face should be clearly visible
    - Supports JPG, JPEG, PNG formats
    """)

# ==================== MAIN CONTENT ====================
# Header
st.markdown("# 😷 Smart Mask Detector")
st.markdown("### AI-Powered Face Mask Detection System")
st.markdown("---")

# Create tabs for better organization
tab1, tab2 = st.tabs(["📸 Image Upload", "🎥 Live Webcam"])


with tab1:
    st.markdown("### Upload an Image for Mask Detection")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"], key="image_uploader")
    
    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1])  # Two equal columns
        
        with col1:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)
        
        with col2:
            st.markdown("### 🔍 Detection Result")
            
            # Preprocess
            img = image.resize((224, 224))
            img = np.array(img).astype("float32") / 255.0
            img = np.expand_dims(img, axis=0)
            
            # Prediction
            with st.spinner("Analyzing..."):
                preds = model.predict(img)
                i = np.argmax(preds[0])
                label = labels[i]
                confidence = preds[0][i]
            
            # Display result with appropriate styling
            if label == "Mask":
                st.success(f"### ✅ **{label} Detected**")
                st.balloons()
            else:
                st.error(f"### ❌ **{label} Detected**")
            
            st.progress(float(confidence))
            st.metric("Confidence Score", f"{confidence*100:.2f}%")
            
            # Additional info
            st.info("💡 This prediction is based on AI model analysis.") 

with tab2:
    st.markdown("### Real-time Mask Detection using Webcam")
    st.warning("⚠️ Note: This will open your webcam. Press 'q' to quit.")
    
    if st.button("🎥 Start Webcam Detection", key="webcam_btn"):
        cap = cv2.VideoCapture(0)
        
        # Create placeholder for webcam feed
        frame_placeholder = st.empty()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to access webcam")
                break
            
            # Process frame
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img, (224, 224))
            img_resized = img_resized.astype("float32") / 255.0
            img_resized = np.expand_dims(img_resized, axis=0)
            
            # Prediction
            preds = model.predict(img_resized)
            i = np.argmax(preds[0])
            label = labels[i]
            confidence = preds[0][i]
            
            # Add text to frame
            text = f"{label}: {confidence*100:.2f}%"
            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
            cv2.putText(frame, text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            # Add border based on prediction
            border_color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
            frame = cv2.copyMakeBorder(frame, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=border_color)
            
            # Display frame
            frame_placeholder.image(frame, channels="BGR", width=700)
            
            # Break condition
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        frame_placeholder.empty()
        st.info("Webcam stopped.")

# ==================== FOOTER ====================
# ==================== FOOTER ====================
st.markdown("---")
st.markdown("""
<style>
.dark-footer {
    background: linear-gradient(135deg, #1e2a3a 0%, #0f1724 100%);
    padding: 25px;
    border-radius: 15px;
    margin-top: 30px;
    text-align: center;
    box-shadow: 0 -4px 15px rgba(0,0,0,0.2);
    border-top: 2px solid #00d2ff;
}
.dark-footer p {
    color: #e0e0e0;
    margin: 8px 0;
    font-size: 14px;
}
.dark-footer .footer-title {
    color: #00d2ff;
    font-size: 18px;
    font-weight: bold;
    margin-bottom: 12px;
}
.dark-footer .footer-copyright {
    color: #a0a0a0;
    font-size: 12px;
    margin-top: 12px;
}
.dark-footer .heart {
    color: #ff6b6b;
}
</style>

<div class="dark-footer">
    <div class="footer-title">
        🚀 Built with Streamlit | TensorFlow | OpenCV
    </div>
    <p>© 2026 <strong>S Sana Rahiman</strong> | All Rights Reserved</p>
    <p class="footer-copyright">
        ⭐ Made with <span class="heart">❤️</span> for Public Health & Safety
    </p>
    <p class="footer-copyright">
        🤖 AI-Powered Mask Detection System | Real-time Face Analysis
    </p>
</div>
""", unsafe_allow_html=True)