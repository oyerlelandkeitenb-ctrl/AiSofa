import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.decomposition import PCA
import joblib
import time
import sys

# ================= 1. 加载真实物理数据 =================
print("📊 正在加载 eaai_dataset.npz...")
try:
    data = np.load('eaai_dataset.npz')
    X_raw = data['X']  # 形状: (999, 10503)
    Y_raw = data['Y']  # 形状: (999, 3501)
except FileNotFoundError:
    print("❌ 找不到 eaai_dataset.npz，请先运行数据生成脚本！")
    sys.exit(1)

print(f"📦 原始输入维度: X {X_raw.shape}, Y {Y_raw.shape}")

# ================= 2. 核心魔法：PCA 降维 (对齐论文) =================
print("🪄 正在执行 PCA 降维压缩 (提取 99% 的核心方差特征)...")
start_pca = time.time()

# 论文精髓：极大降低维度，避免过拟合，提升训练速度
pca_X = PCA(n_components=0.99)
X_reduced = pca_X.fit_transform(X_raw)

pca_Y = PCA(n_components=0.99)
Y_reduced = pca_Y.fit_transform(Y_raw)

print(f"⏱️ PCA 压缩耗时: {time.time() - start_pca:.2f} 秒")

# 动态获取降维后的实际维度
input_pca_dim = X_reduced.shape[1]
output_pca_dim = Y_reduced.shape[1]

print(f"✅ 降维奇迹发生！")
print(f"   ➤ X 从 {X_raw.shape[1]} 维 被压缩到了 仅剩 【{input_pca_dim}】 维！")
print(f"   ➤ Y 从 {Y_raw.shape[1]} 维 被压缩到了 仅剩 【{output_pca_dim}】 维！")

# 保存刻度尺，后续 3D 视觉推理时必须用它“解压缩”
joblib.dump(pca_X, 'pca_X_model.pkl')
joblib.dump(pca_Y, 'pca_Y_model.pkl')


# ================= 3. 构建滑动窗口数据集 =================
class PCADataset(Dataset):
    def __init__(self, X, Y, window_size=5):
        self.X = []
        self.Y = []
        # 构造时序窗口，让 LSTM 记住前几帧的历史
        for i in range(len(X) - window_size):
            self.X.append(X[i: i + window_size])
            self.Y.append(Y[i + window_size - 1])  # 预测当前窗口的下一步

        self.X = torch.tensor(np.array(self.X), dtype=torch.float32)
        self.Y = torch.tensor(np.array(self.Y), dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


window_size = 5
dataset = PCADataset(X_reduced, Y_reduced, window_size=window_size)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)


# ================= 4. 定义 LSTM 网络架构 =================
class PCALSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(PCALSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.01)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"💻 当前使用设备: {device}")

# 核心修复点：动态接收 PCA 压缩后的维度
model = PCALSTM(input_size=input_pca_dim, hidden_size=128, num_layers=2, output_size=output_pca_dim).to(device)

# ================= 5. 极速训练 =================
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

print("🚀 开始训练顶刊复现版 PCA-LSTM 模型...")
epochs = 500
for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    for batch_X, batch_Y in dataloader:
        batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)

        optimizer.zero_grad()
        predictions = model(batch_X)
        loss = criterion(predictions, batch_Y)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    if (epoch + 1) % 50 == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss / len(dataloader):.8f}')

torch.save(model.state_dict(), 'pca_lstm_surrogate.pth')
print("🎉 顶刊复现版模型训练完成！大脑已保存为 pca_lstm_surrogate.pth")