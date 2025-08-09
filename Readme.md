# 🧠 Breast Tumor Classification (CNN + Streamlit)

## 📌 Overview
This project implements a Convolutional Neural Network (CNN) to classify breast tumor images into three categories:
1. Benign Tumor (non-cancerous)
2. Malignant Tumor (cancerous)
3. No Tumor (normal image)

It also includes a Streamlit web application to:
- Upload an image and classify it
- Upload a video and classify its frames

---

## 🗂 Dataset
- Source: Local dataset (originally from Kaggle)
- Classes:
  - Benign
  - Malignant
  - No Tumor

---

## 🛠 Technologies Used
- Python
- TensorFlow / Keras
- NumPy, Pandas, Matplotlib, scikit-learn
- OpenCV, Pillow
- Streamlit
- pyttsx3 (text-to-speech)

---

## 📊 Model Performance
- Accuracy: ~82% on validation data
- Model trained for 20 epochs

---

## 🚀 How to Run Locally
1. Clone the repository:
`bash
git clone https://github.com/username/tumor-classification.git
cd tumor-classification

Install dependencies:
pip install -r requirements.txt 


Run the app:
streamlit run app.py 


Automatic Download of Trained Model
The application includes code to automatically download the trained model from Google Drive using the gdown library. This means the model file does not need to be included in the repository; it will be downloaded automatically on the first run if it’s not already present locally.


Project Structure
tumor-classification/
 ├── app.py # 
 ├── train.py # 
 ├── tumor_classifier_model.h5 # 
 ─ requirements.txt #  
 ├── README.md #  
 ├── assets/ #  
 │ └── background.jpg 
 └── results/ #
 ├── loss_curve.png
  └── confusion_matrix.png 



Author
Qusai Ismail Alissa
📧 qusai.issa.ml@gmail.com


License
This project is licensed under the MIT License.