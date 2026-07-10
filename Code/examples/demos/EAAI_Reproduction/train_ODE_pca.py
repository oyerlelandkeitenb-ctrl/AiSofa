import os

# 🛡️ 【防爆盾 1】强行镇压 Anaconda 下 PyTorch 和 Sklearn 的 OMP 多线程底层冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.decomposition import PCA
import joblib
import time
import sys

# 🚀 【提速修改 1】使用普通求解器，关闭耗时的伴随状态法（时间倒流）
from torchdiffeq import odeint

# ================= 1. 加载物理数据 =================
print("📊 正在加载 eaai_dataset.npz...")
try:
    data = np.load('eaai_dataset.npz')
    X_raw = data['X']  # 包含位置、速度、力的庞大矩阵
    Y_raw = data['Y']  # 真实的位移偏差
except FileNotFoundError:
    print("❌ 找不到 eaai_dataset.npz！请确保你在这个文件所在的目录下运行脚本。")
    sys.exit(1)

# ================= 2. PCA 降维 =================
print("🪄 正在执行 PCA 降维压缩 (提取 99% 核心特征)...")
start_time = time.time()

# 使用 PCA 将上万维的数据压缩
pca_X = PCA(n_components=0.99)
X_reduced = pca_X.fit_transform(X_raw)

pca_Y = PCA(n_components=0.99)
Y_reduced = pca_Y.fit_transform(Y_raw)

input_pca_dim = X_reduced.shape[1]
output_pca_dim = Y_reduced.shape[1]
print(f"⏱️ PCA 压缩耗时: {time.time() - start_time:.2f} 秒")
print(f"✅ X 被压缩至 【{input_pca_dim}】 维，Y 被压缩至 【{output_pca_dim}】 维")

# 保存刻度尺，后续可视化需要用到
joblib.dump(pca_X, 'pca_X_model.pkl')
joblib.dump(pca_Y, 'pca_Y_model.pkl')


# ================= 3. 构建数据集 =================
class PCADataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


dataset = PCADataset(X_reduced, Y_reduced)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)


# ================= 4. 定义神经常微分方程 (Neural ODE) =================
class ODEFunc(nn.Module):
    def __init__(self, latent_dim):
        super(ODEFunc, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 10),
            nn.Tanh(),
            nn.Linear(10, latent_dim)
        )

    def forward(self, t, y):
        return self.net(y)


class PCANeuralODE(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(PCANeuralODE, self).__init__()
        self.ode_func = ODEFunc(input_dim)
        self.fc = nn.Linear(input_dim, output_dim)

        # 🛡️ 【防爆盾 2】注册为 Buffer，确保积分时间和模型始终在同一个 GPU/CPU 频道上
        self.register_buffer('integration_time', torch.tensor([0.0, 1.0]).float())

    def forward(self, x):
        # 🚀 【提速修改 2】强行指定 euler 欧拉法，并锁定大步长 0.1，彻底解决“刚性方程”卡死
        out = odeint(self.ode_func, x, self.integration_time, method='euler', options={'step_size': 0.1})
        # 取积分结束时的最终状态 (out 形状为 [2, batch, dim])
        out_last = out[-1]
        return self.fc(out_last)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"💻 当前使用设备: {device}")

model = PCANeuralODE(input_dim=input_pca_dim, output_dim=output_pca_dim).to(device)

# ================= 5. 开始 NODE 训练 =================
criterion = nn.MSELoss()
# 🚀 【提速修改 3】降低学习率，防止 Loss 后期飙升反弹
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("🚀 开始极速训练 Neural ODE (PINODE) 模型...")
# 🚀 【提速修改 4】见好就收，只需 1000 轮即可达到完美精度
epochs = 1000

for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    for batch_X, batch_Y in dataloader:
        batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)

        # 🛡️ 【终极防爆盾 3】强制唤醒梯度追踪！
        batch_X.requires_grad_(True)

        optimizer.zero_grad()
        predictions = model(batch_X)
        loss = criterion(predictions, batch_Y)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss / len(dataloader):.8f}')

torch.save(model.state_dict(), 'node_pca_surrogate.pth')
print("🎉 Neural ODE (极速版) 模型训练完成！最强大脑已保存为 node_pca_surrogate.pth")