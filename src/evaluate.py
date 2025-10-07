#!/usr/bin/env python3
import os
import torch
from sklearn.metrics import classification_report
from data_preprocessing import extract_features
from model import EmotionCNN
from torch.utils.data import DataLoader, TensorDataset

# -------------------------------
# 🔹 Paramètres principaux
# -------------------------------
DATASET_PATH = "/home/sahar/Emotional_speech/Emotional_speech_dataset"
BATCH_SIZE = 16
MAX_LEN = 150
MODEL_PATH = "saved_models/emotion_cnn_lstm.pth"

# -------------------------------
# 🔹 Extraction des features
# -------------------------------
print("🔹 Extraction des features...")
X, y = extract_features(DATASET_PATH, augment=False, max_len=MAX_LEN)
print(f"✅ Nombre échantillons extraits : {len(X)} fichiers audio")
# -------------------------------
# 🔹 Chargement du modèle et des labels
# -------------------------------
checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)  # <- correction
le_classes = checkpoint['label_encoder_classes']
# Conversion des labels en indices
y_encoded = [list(le_classes).index(label) for label in y]

# -------------------------------
# 🔹 Conversion en tenseurs
# -------------------------------
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y_encoded, dtype=torch.long)

# Ajouter dimension channel pour CNN
if X_tensor.ndim == 3:
    X_tensor = X_tensor.unsqueeze(1)  # (batch, 1, time, n_mfcc)

# -------------------------------
# 🔹 DataLoader
# -------------------------------
dataset = TensorDataset(X_tensor, y_tensor)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# -------------------------------
# 🔹 Initialisation du modèle
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EmotionCNN(num_classes=len(le_classes)).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# -------------------------------
# 🔹 Évaluation
# -------------------------------
y_true, y_pred = [], []

with torch.no_grad():
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        outputs = model(X_batch)
        _, preds = torch.max(outputs, 1)
        y_true.extend(y_batch.numpy())
        y_pred.extend(preds.cpu().numpy())

# -------------------------------
# 🔹 Rapport de classification
# -------------------------------
print("\n✅ Rapport de classification :\n")
print(classification_report(y_true, y_pred, target_names=le_classes))
