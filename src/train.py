#!/usr/bin/env python3
import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset
from data_preprocessing import extract_features
from model import EmotionCNN  # Ton modèle CNN + LSTM

# -------------------------------
# 🔹 Paramètres principaux
# -------------------------------
DATASET_PATH = "/home/sahar/Emotional_speech/Emotional_speech_dataset"
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 1e-3
MAX_LEN = 150  # longueur fixe pour tous les MFCC
MODEL_PATH = "saved_models/emotion_cnn_lstm.pth"

# -------------------------------
# 🔹 Extraction des features
# -------------------------------
print("🔹 Extraction des features avec augmentation...")
X, y = extract_features(DATASET_PATH, augment=True, max_len=MAX_LEN)
print(f"✅ Nombre d’échantillons extraits : {len(X)} fichiers audio")

# -------------------------------
# 🔹 Encodage des labels
# -------------------------------
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# -------------------------------
# 🔹 Conversion en tenseurs PyTorch
# -------------------------------
X_tensor = torch.tensor(X, dtype=torch.float32)  # (N, time, n_mfcc)
y_tensor = torch.tensor(y_encoded, dtype=torch.long)

# -------------------------------
# 🔹 Séparation train/test
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_tensor, y_tensor, test_size=0.2, random_state=42, stratify=y_tensor
)

# -------------------------------
# 🔹 Vérification et reshape pour CNN
# -------------------------------
# Ajouter dimension "channel" pour CNN : (batch, 1, time, n_mfcc)
if X_train.ndim == 3:
    X_train = X_train.unsqueeze(1)
    X_test = X_test.unsqueeze(1)

print(f"Shape X_train: {X_train.shape}, X_test: {X_test.shape}")

# -------------------------------
# 🔹 DataLoaders
# -------------------------------
train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    TensorDataset(X_test, y_test),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# -------------------------------
# 🔹 Initialisation du modèle
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔹 Utilisation du device : {device}")

model = EmotionCNN(num_classes=len(le.classes_)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# -------------------------------
# 🔹 Boucle d’entraînement
# -------------------------------
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")

print("✅ Entraînement terminé avec succès !")

# -------------------------------
# 🔹 Sauvegarde du modèle et des labels
# -------------------------------
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
torch.save({
    'model_state_dict': model.state_dict(),
    'label_encoder_classes': le.classes_
}, MODEL_PATH)

print(f"✅ Modèle sauvegardé dans : {MODEL_PATH}")
