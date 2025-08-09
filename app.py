import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import pyttsx3
import base64
import os
import gdown  

model_path = 'tumor_classifier_model.h5'
if not os.path.exists(model_path):
    url = 'https://drive.google.com/uc?export=download&id=1Icsyhw_xR_sAWIHAEOewz1J-0KE2tZ9c'  
    gdown.download(url, model_path, quiet=False)

# الآن حمّل النموذج
from tensorflow.keras.models import load_model
model = load_model(model_path)


classes = ['ورم حميد', 'ورم خبيث', 'ليست صورة ورم']  # تسميات الفئات

def speak_result(result_text):
    engine = pyttsx3.init()
    engine.say(result_text)
    engine.runAndWait()

def set_background(image_path):
    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode()
    css = f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{encoded}");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# استدعاء الخلفية من مجلد assets (تأكد من رفع الصورة هناك)
set_background("assets/ww5.jpg")

def classify_image(image):
    img = image.resize((224, 224))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)
    class_index = np.argmax(predictions)
    confidence = predictions[0][class_index] * 100
    return classes[class_index], confidence

def classify_frame(frame):
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return classify_image(img)

st.title("تصنيف الأورام: صور وفيديوهات")
st.write("اختر نوع الإدخال لتحليل الصور أو الفيديوهات لتصنيف الأورام.")

input_type = st.radio("اختر نوع الإدخال:", ["صورة", "فيديو"])

if input_type == "صورة":
    uploaded_image = st.file_uploader("ارفع صورة للتصنيف", type=['jpg', 'png', 'jpeg'])
    if uploaded_image is not None:
        img = Image.open(uploaded_image)
        st.image(img, caption="الصورة المدخلة", use_container_width=True)
        result, confidence = classify_image(img)
        st.success(f"النتيجة: {result}")
        st.info(f"نسبة الثقة: {confidence:.2f}%")
        speak_result(f"{result} بنسبة {confidence:.2f} بالمئة")

elif input_type == "فيديو":
    uploaded_video = st.file_uploader("ارفع فيديو لتحليل الإطارات", type=['mp4', 'avi', 'mov'])
    if uploaded_video is not None:
        tfile = open("temp_video.mp4", "wb")
        tfile.write(uploaded_video.read())
        tfile.close()

        cap = cv2.VideoCapture("temp_video.mp4")
        if not cap.isOpened():
            st.error("تعذر فتح الفيديو. تأكد من الملف!")
        else:
            frame_count = 0
            stframe = st.empty()
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.warning("انتهى الفيديو أو تعذر قراءة إطار.")
                    break
                frame_count += 1
                if frame_count % 100 == 0:
                    result, confidence = classify_frame(frame)
                    st.write(f"الإطار {frame_count}: {result} (الثقة: {confidence:.2f}%)")
                    frame = cv2.putText(frame, f"{result}: {confidence:.2f}%", (10, 50),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
                    speak_result(f"{result} بنسبة {confidence:.2f} بالمئة")
                stframe.image(frame, channels="BGR", use_container_width=True)
            cap.release()
            os.remove("temp_video.mp4")  # حذف الملف المؤقت بعد الانتهاء
            st.success("تم تحليل الفيديو بالكامل!")