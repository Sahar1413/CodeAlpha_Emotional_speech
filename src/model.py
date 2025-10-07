import torch
import torch.nn as nn
import torch.nn.functional as F

class EmotionCNN(nn.Module):
    def __init__(self, num_classes, lstm_hidden_size=128, lstm_layers=1):
        super(EmotionCNN, self).__init__()
        
        # CNN pour extraire les features
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2,2)),  # réduit dimensions (150,40) -> (75,20)
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2,2))   # (75,20) -> (37,10)
        )
        
        # LSTM
        # input_size = channels*height après CNN
        self.lstm_input_size = 32 * 37  # channels * height
        self.lstm = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True
        )
        
        # Fully connected pour classification
        self.fc = nn.Linear(lstm_hidden_size, num_classes)
    
    def forward(self, x):
        # x: (batch, 1, 150, 40)
        x = self.cnn(x)  # sortie CNN: (batch, channels, H, W)
        
        batch_size, channels, H, W = x.size()
        # préparer pour LSTM: seq_len = W, features = channels*H
        x = x.permute(0, 3, 1, 2)           # (batch, W, channels, H)
        x = x.reshape(batch_size, W, channels*H)  # (batch, seq_len=W, input_size)
        
        # LSTM
        _, (h_n, _) = self.lstm(x)          # h_n: (num_layers, batch, hidden_size)
        out = h_n[-1]                        # dernière couche du LSTM
        out = self.fc(out)
        return out
