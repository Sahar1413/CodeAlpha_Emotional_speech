import os
import numpy as np
import librosa
import random

def augment_signal(signal, sr):
    # 1️⃣ Time stretch
    if random.random() < 0.3:
        rate = random.uniform(0.9, 1.1)
        signal = librosa.effects.time_stretch(y=signal, rate=rate)

    # 2️⃣ Pitch shift
    if random.random() < 0.3:
        n_steps = random.randint(-2, 2)
        signal = librosa.effects.pitch_shift(signal, sr=sr, n_steps=n_steps)

    # 3️⃣ Add noise
    if random.random() < 0.3:
        noise = 0.005 * np.random.randn(len(signal))
        signal = signal + noise

    return signal

def extract_features(dataset_path, n_mfcc=40, max_len=150, augment=False):
    X, y = [], []
    emotions_map = {
        '01':'neutral', '02':'calm', '03':'happy', '04':'sad',
        '05':'angry', '06':'fearful', '07':'disgust', '08':'surprised'
    }

    for actor in os.listdir(dataset_path):
        actor_path = os.path.join(dataset_path, actor)
        if not os.path.isdir(actor_path):
            continue
        for file in os.listdir(actor_path):
            if file.endswith(".wav"):
                file_path = os.path.join(actor_path, file)
                signal, sr = librosa.load(file_path, sr=16000)
                if augment:
                    signal = augment_signal(signal, sr)

                mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc)
                mfcc = (mfcc - np.mean(mfcc)) / np.std(mfcc)  # Normalisation
                # Pad ou tronquer pour avoir la même longueur
                if mfcc.shape[1] < max_len:
                    pad_width = max_len - mfcc.shape[1]
                    mfcc = np.pad(mfcc, pad_width=((0,0),(0,pad_width)), mode='constant')
                else:
                    mfcc = mfcc[:, :max_len]
                mfcc = mfcc.T  # transpose pour que le temps soit la première dimension
                X.append(mfcc)
                emotion_id = file.split("-")[2]
                y.append(emotions_map[emotion_id])

    return np.array(X, dtype=np.float32), np.array(y)
