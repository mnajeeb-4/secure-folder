import streamlit as st
import tempfile
from pathlib import Path
import cv2
import numpy as np
import os
import json
import time
from locker_core import (
    EncryptionManager, PasswordManager, FileManager,
    FaceAuthenticator, AccessLogger, AnomalyDetector,
    PasswordStrengthAnalyzer, ENCRYPTED_STORAGE_DIR, DATASET_DIR, LOG_FILE
)

st.set_page_config(page_title="Secure File Locker", layout="wide")
st.title("🔒 Secure File & Folder Locker with AI")

# Initialize core components
@st.cache_resource
def get_encryption_manager():
    return EncryptionManager()

@st.cache_resource
def get_password_manager():
    return PasswordManager()

@st.cache_resource
def get_file_manager():
    return FileManager()

@st.cache_resource
def get_face_authenticator():
    return FaceAuthenticator()

@st.cache_resource
def get_logger():
    return AccessLogger()

@st.cache_resource
def get_anomaly_detector():
    return AnomalyDetector()

@st.cache_resource
def get_password_strength():
    return PasswordStrengthAnalyzer()

# Load face model if exists
face_auth = get_face_authenticator()
if not face_auth.load_model():
    st.info("Face model not found. Please train it in the 'Train Face Model' section.")

# ------------------------------------------------------------
# Sidebar: Navigation / Actions
# ------------------------------------------------------------
st.sidebar.header("Actions")
action = st.sidebar.selectbox(
    "Choose action",
    ["Encrypt Files/Folders", "Decrypt (Unlock)", "Train Face Model", "Face Authentication Test", "View Logs"]
)

# ------------------------------------------------------------
# Main content
# ------------------------------------------------------------
if action == "Encrypt Files/Folders":
    st.subheader("Encrypt Files or Folders")
    
    # File uploader for files
    uploaded_files = st.file_uploader("Upload files to encrypt", accept_multiple_files=True)
    folder_path = st.text_input("Or enter folder path to encrypt (absolute path)")
    
    password = st.text_input("Enter password", type="password")
    confirm_password = st.text_input("Confirm password", type="password")
    
    if password:
        strength_analyzer = get_password_strength()
        label, _ = strength_analyzer.analyze(password)
        st.write(f"Password strength: **{label}**")
    
    if st.button("Encrypt"):
        if password != confirm_password:
            st.error("Passwords do not match.")
        elif not password:
            st.error("Password cannot be empty.")
        else:
            selected_paths = []
            # Handle uploaded files
            if uploaded_files:
                for uploaded_file in uploaded_files:
                    # Save to temp
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix)
                    tmp.write(uploaded_file.getvalue())
                    tmp.close()
                    selected_paths.append(Path(tmp.name))
            # Handle folder
            if folder_path:
                folder = Path(folder_path)
                if folder.exists() and folder.is_dir():
                    selected_paths.append(folder)
                else:
                    st.error("Invalid folder path.")
            
            if not selected_paths:
                st.error("No files or folders selected.")
            else:
                # Proceed encryption
                enc_manager = get_encryption_manager()
                try:
                    encrypted_paths = []
                    for path in selected_paths:
                        if path.is_file():
                            enc = enc_manager.encrypt_file(path, password)
                            encrypted_paths.append(enc)
                        elif path.is_dir():
                            enc_list = enc_manager.encrypt_folder(path, password)
                            encrypted_paths.extend(enc_list)
                    # Store password hash (in a secure way, here we just show)
                    pwd_manager = get_password_manager()
                    hash_val = pwd_manager.hash_password(password)
                    st.success(f"Encrypted {len(encrypted_paths)} items.")
                    st.write("Encrypted files saved to:", str(ENCRYPTED_STORAGE_DIR))
                    # Optionally delete originals
                    if st.checkbox("Delete original files/folders after encryption?"):
                        for path in selected_paths:
                            FileManager.delete_original(path)
                        st.info("Originals deleted.")
                except Exception as e:
                    st.error(f"Encryption failed: {e}")

elif action == "Decrypt (Unlock)":
    st.subheader("Unlock and Decrypt Files")
    
    # Step 1: Face authentication
    st.write("### Step 1: Face Authentication")
    auth_method = st.radio("Authentication method", ["Webcam Capture", "Upload Image"])
    
    face_ok = False
    person = None
    if auth_method == "Webcam Capture":
        img_file = st.camera_input("Take a picture")
        if img_file is not None:
            # Save image to temp
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
            tmp.write(img_file.getvalue())
            tmp.close()
            img_path = Path(tmp.name)
            face_ok, person = face_auth.authenticate_image(img_path)
            if face_ok:
                st.success(f"Authenticated: {person}")
            else:
                st.error("Face authentication failed.")
    else:
        uploaded_img = st.file_uploader("Upload a face image", type=["jpg", "png", "jpeg"])
        if uploaded_img is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
            tmp.write(uploaded_img.getvalue())
            tmp.close()
            img_path = Path(tmp.name)
            face_ok, person = face_auth.authenticate_image(img_path)
            if face_ok:
                st.success(f"Authenticated: {person}")
            else:
                st.error("Face authentication failed.")
    
    # Log attempt
    logger = get_logger()
    logger.log_attempt(face_ok, person or "unknown", method="face")
    
    # Check anomaly
    if face_ok:
        anomaly = get_anomaly_detector()
        last_log = None
        try:
            with open(LOG_FILE, 'r') as f:
                lines = f.readlines()
            if lines:
                last_log = json.loads(lines[-1].strip())
        except:
            pass
        if last_log and anomaly.predict(last_log):
            st.warning("⚠️ Anomaly detected in access pattern. Proceed with caution.")
    
    if face_ok:
        st.write("### Step 2: Password Verification")
        password = st.text_input("Enter the password for decryption", type="password")
        if st.button("Decrypt"):
            if not password:
                st.error("Password required.")
            else:
                # Here we would verify password against stored hash.
                # For demo, we just attempt decryption.
                enc_manager = get_encryption_manager()
                # Let user choose encrypted files
                enc_files = st.file_uploader("Select encrypted files (.enc) to decrypt", accept_multiple_files=True)
                if not enc_files:
                    st.info("Please upload encrypted files.")
                else:
                    success_count = 0
                    for enc_file in enc_files:
                        # Save uploaded file to temp
                        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".enc")
                        tmp.write(enc_file.getvalue())
                        tmp.close()
                        enc_path = Path(tmp.name)
                        try:
                            dec_path = enc_manager.decrypt_file(enc_path, password)
                            st.success(f"Decrypted: {dec_path}")
                            success_count += 1
                        except Exception as e:
                            st.error(f"Decryption failed for {enc_file.name}: {e}")
                    if success_count > 0:
                        st.success(f"Decrypted {success_count} files.")
                        logger.log_attempt(True, person, method="password")
                    else:
                        logger.log_attempt(False, person, method="password")
    else:
        st.info("Please complete face authentication first.")

# =============================================================================
# یہاں "Train Face Model" کا مکمل اپڈیٹ شدہ سیکشن ہے۔
# اب صارف براہِ راست ایپ کے اندر تصویریں اپ لوڈ/کیپچر کر کے ٹریننگ کر سکتا ہے۔
# =============================================================================
elif action == "Train Face Model":
    st.subheader("Train Face Recognition Model")
    
    st.write("### Step 1: Add Face Images to Dataset")
    person_name = st.text_input("Enter person's name (e.g., Ali, John):")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Option A: Upload Images**")
        uploaded_images = st.file_uploader("Upload face images (JPG/PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="upload_train")
    
    with col2:
        st.write("**Option B: Capture from Webcam**")
        captured_img = st.camera_input("Take a picture", key="camera_train")
    
    if st.button("Save Images & Train Model"):
        if not person_name:
            st.error("Please enter a valid name.")
            st.stop()
        
        # خود بخود ڈائرکٹری بنانا اور تصویریں محفوظ کرنا
        target_dir = DATASET_DIR / person_name
        target_dir.mkdir(parents=True, exist_ok=True)
        
        saved_count = 0
        
        # اپ لوڈ کی گئی تصویریں محفوظ کریں
        if uploaded_images:
            for i, img_file in enumerate(uploaded_images):
                try:
                    file_path = target_dir / f"{person_name}_{i+1}.jpg"
                    with open(file_path, "wb") as f:
                        f.write(img_file.getvalue())
                    saved_count += 1
                except Exception as e:
                    st.error(f"Failed to save {img_file.name}: {e}")
        
        # کیم سے کیپچر کی گئی تصویر محفوظ کریں
        if captured_img:
            try:
                file_path = target_dir / f"{person_name}_captured.jpg"
                with open(file_path, "wb") as f:
                    f.write(captured_img.getvalue())
                saved_count += 1
            except Exception as e:
                st.error(f"Failed to save captured image: {e}")
        
        if saved_count == 0:
            st.error("No images were uploaded or captured. Please add at least 1 image.")
        else:
            st.success(f"✅ Saved {saved_count} images to `{target_dir}`.")
            
            # ماڈل کو ٹرین کریں
            with st.spinner("🔄 Training face model on updated dataset..."):
                try:
                    if face_auth.train():
                        st.balloons()
                        st.success("🎉 Face model trained successfully! Now you can use Face Authentication.")
                    else:
                        st.error("Training failed. Ensure the uploaded images contain clear faces.")
                except Exception as e:
                    st.error(f"Training error: {e}")

# =============================================================================

elif action == "Face Authentication Test":
    st.subheader("Test Face Authentication")
    auth_method = st.radio("Authentication method", ["Webcam Capture", "Upload Image"])
    if auth_method == "Webcam Capture":
        img_file = st.camera_input("Take a picture")
        if img_file:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
            tmp.write(img_file.getvalue())
            tmp.close()
            img_path = Path(tmp.name)
            ok, person = face_auth.authenticate_image(img_path)
            if ok:
                st.success(f"Authenticated: {person}")
            else:
                st.error("Not recognized.")
    else:
        uploaded_img = st.file_uploader("Upload a face image", type=["jpg", "png", "jpeg"])
        if uploaded_img:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
            tmp.write(uploaded_img.getvalue())
            tmp.close()
            img_path = Path(tmp.name)
            ok, person = face_auth.authenticate_image(img_path)
            if ok:
                st.success(f"Authenticated: {person}")
            else:
                st.error("Not recognized.")

elif action == "View Logs":
    st.subheader("Access Logs")
    try:
        with open(LOG_FILE, 'r') as f:
            lines = f.readlines()
        if lines:
            st.text("".join(lines))
        else:
            st.info("No logs yet.")
    except FileNotFoundError:
        st.info("Log file not found.")
