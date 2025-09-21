import torch
import torchaudio
import librosa
import numpy as np

# 加载音频文件
def load_audio(filename):
    print(f"开始加载音频文件: {filename}")
    waveform, sample_rate = torchaudio.load(filename)
    print(f"音频文件 {filename} 加载成功，采样率: {sample_rate}")
    return waveform, sample_rate

# 提取音频特征（使用librosa库提取MFCC特征）
def extract_features(waveform, sample_rate, n_mfcc=40):
    print("开始提取音频特征...")
    waveform_np = waveform.numpy()[0]
    mfcc = librosa.feature.mfcc(y=waveform_np, sr=sample_rate, n_mfcc=n_mfcc)
    # 转换为适合LSTM的形式（1, time, features）
    mfcc = np.transpose(mfcc, (1, 0))
    mfcc = np.expand_dims(mfcc, 0)
    print("音频特征提取完成")
    return torch.tensor(mfcc, dtype=torch.float32)

# 预训练模型类
class EmotionRecognizer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=40, hidden_size=64, num_layers=2, batch_first=True)
        self.fc = torch.nn.Linear(64, 4)  # 假设我们有4种情绪类别

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        x = self.fc(h_n[-1])
        return x

# 模拟一个预训练的模型加载过程
def load_pretrained_model():
    print("开始加载预训练模型...")
    model = EmotionRecognizer()
    # 模型参数加载逻辑
    print("预训练模型加载完成")
    return model

# 使用模型进行预测
def predict_emotion(model, features):
    print("开始进行情绪预测...")
    outputs = model(features)
    _, predicted = torch.max(outputs, 1)
    emotions = ['Happy', 'Sad', 'Angry', 'Neutral']
    print("情绪预测完成")
    return emotions[predicted.item()]

# 主执行函数
def main():
    audio_path = 'others/加油.wav'
    #audio_path = 'others/我太难了.wav'
    print("程序启动，开始执行语音情感分析流程")
    waveform, sample_rate = load_audio(audio_path)
    features = extract_features(waveform, sample_rate)
    model = load_pretrained_model()
    emotion = predict_emotion(model, features)
    print(f"Predicted Emotion: {emotion}")
    print("语音情感分析流程结束")

if __name__ == "__main__":
    main()
