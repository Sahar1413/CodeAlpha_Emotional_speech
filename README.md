🎙️ Speech Emotion Recognition — CNN + LSTM

This project explores **emotion recognition from speech audio** using a hybrid **CNN + LSTM** deep learning model.
It analyzes **MFCC (Mel-frequency cepstral coefficients)** features extracted from audio signals to predict human emotions such as **happy, sad, angry, calm**, and more.
📊 Dataset

We used the Emotional Speech Dataset, which contains 1,440 audio samples across 8 emotion classes:

| Emotion | Classes   |
| ------- | --------- |
| 0       | Angry     |
| 1       | Calm      |
| 2       | Disgust   |
| 3       | Fearful   |
| 4       | Happy     |
| 5       | Neutral   |
| 6       | Sad       |
| 7       | Surprised |

Each audio file was preprocessed into **MFCC features** and normalized for training.
 🧠 Model Architecture

The model combines **Convolutional Neural Networks (CNN)and Long Short-Term Memory (LSTM)layers to capture both spatial and temporal information from speech features.
 Model Pipeline:



* CNN captures spatial feature patterns from MFCCs
* LSTMc aptures sequential dependencies over time
* Dense layer outputs emotion probabilities across 8 classes

⚙️ Training

Training setup:

* Loss:CrossEntropyLoss
* Optimizer:Adam
* Epochs:20
* Batch Size: 32
* Validation Split:20%

During training, the loss decreased from **~2.0 to ~0.1**, showing strong convergence.

You can retrain or fine-tune using:

```bash
python src/train.py
```
🧪 Evaluation

To test the trained model on the validation or test dataset:

```bash
python src/evaluate.py
```

Expected accuracy on the test set: **~80%**, with best performance on *angry*, *disgust*, and *surprised* classes.

## 🧩 Download Dataset & Pretrained Models

The dataset and pretrained CNN+LSTM models are stored on Google Drive (too large for GitHub).
You can download them automatically using the included script:

Step 1 — Install dependencies

```bash
pip install -r requirements.txt
pip install gdown
```

Step 2 — Run the downloader

```bash
python download_assets.py
```

This will:

* Download the assets from Google Drive : https://drive.google.com/file/d/1gqlQqy_ojzzLXNUX2mT8FElxhIdzcZ_d/view?usp=drive_link
* Extract them into:

  ```
  data/
  models/
  saved_models/
  ```
* Delete the ZIP file to save space

### File structure after extraction:

```
data/
 ├── X_train.npy
 ├── X_val.npy
 ├── y_train.npy
 └── y_val.npy

models/
 └── cnn_lstm_model.pt

saved_models/
 └── emotion_cnn_lstm.pth
```

---

 📈 Results Visualization

Training progress and metrics can be visualized with:

* **Loss curve**
* **Accuracy per epoch**
* **Confusion matrix**

Example (from training):

```
Epoch 20/20 — Loss: 0.12 — Accuracy: 80%
```

---

🎬 LinkedIn Demo

This project was showcased in a short LinkedIn video highlighting:

* Dataset overview
* CNN + LSTM architecture diagram
* Training evolution
* Accuracy and evaluation results

🎥 Exploring emotions from speech with deep learning — predicting human emotions from audio!

---

 🧰 Project Structure

```
CodeAlpha_Emotional_speech/
├── data/                 # MFCC feature arrays (after download)
├── models/               # Trained CNN+LSTM models
├── saved_models/         # Checkpoints
├── src/
│   ├── data_preprocessing.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── requirements.txt
├── download_assets.py
└── README.md
🧑‍💻 Author

👩‍💻 Sahar Mlayah
CodeAlpha Deep Learning Internship Project

