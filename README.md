😷 Face Mask Detection App
  📌Overview

This project detects whether a person is wearing a mask or not using Deep Learning.

It includes:

* Model training
* Real-time detection (OpenCV)
* Web UI using Streamlit
  
🧠 How This Project Was Built (Step-by-Step)

1️⃣ Create Project Folder
First, create a main folder for the project.

2️⃣ Create Virtual Environment
Before starting, create a virtual environment to manage dependencies.
Command:
python -m venv venv
venv\Scripts\activate

3️⃣ Add Dataset
Add your dataset inside the project folder.
Structure:
* dataset/
 * with_mask/
  * without_mask/
    
4️⃣ Train the Model
Create a file `train.py` and run it.

Command:
python train.py

👉 This step:

* Trains the model using dataset
* Takes time depending on system
* Generates: **mask_detector.h5** (trained model)

5️⃣ Create Requirements File
Create `requirements.txt` and add all dependencies.
This helps others install packages easily.
Command:
pip install -r requirements.txt

6️⃣ Create Detection Script

Create `detect.py`

👉 This file:
* Uses webcam
* Detects Mask / No Mask in real-time

Command:
python detect.py

7️⃣ Create UI (Streamlit App)
Create `app.py`

👉 This provides:

* Image upload detection
* Live webcam detection
* Interactive UI

Run using:
streamlit run app.py

📂 Project Structure

mask-detector-app/
│── dataset/ (not uploaded to GitHub)

│── train.py

│── detect.py

│── app.py

│── mask_detector.h5

│── requirements.txt

│── .gitignore

 ▶️ How to Run (Complete Setup)

1. Clone repository
   git clone https://github.com/sanarahman637/mask-detector-app.git

2. Go to folder
   cd mask-detector-app

3. Create virtual environment
   python -m venv venv
   venv\Scripts\activate

4. Install dependencies
   pip install -r requirements.txt

5. Run app
   streamlit run app.py

📊 Features

* Real-time mask detection
* Image upload detection
* Webcam detection
* Deep Learning model (CNN)
* Simple UI using Streamlit

📁 Dataset

Dataset is not included in this repository due to size.

You can use any public Face Mask dataset.

🚀 Future Improvements

* Improve accuracy
* Deploy online
* Add mobile support
* Add face detection bounding boxes

👩‍💻 Author
S Sana Rahiman

⭐ Note
* Virtual environment (venv) is not uploaded
* Dataset is not uploaded
* Only model and code are included
