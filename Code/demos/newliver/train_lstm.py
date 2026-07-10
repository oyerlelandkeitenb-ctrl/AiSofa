import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import time
import joblib

# ================= 1. 超参数配置区 =================
CSV_FILE = 'beam_node_level_dataset.csv'
SEQ_LENGTH = 10  # 滑动窗口长度 (看前10帧预测第11帧)
BATCH_SIZE = 32  # 批次大小
HIDDEN_SIZE = 128  # LSTM 隐藏层神经元数量
NUM_LAYERS = 2  # LSTM 层数
LEARNING_RATE = 0.001  # 学习率
EPOCHS = 50  # 训练轮数

# 检查是否有 GPU 加速
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 使用设备: {device}")

# ================= 2. 数据加载与预处理 =================
print("📊 正在加载和处理数据...")
df = pd.read_csv(CSV_FILE)

# 动态拆分特征：把“力”作为输入，把“位移”作为输出目标
# 根据咱们的表头命名规则自动抓取列名
force_cols = [col for col in df.columns if 'ExtForce' in col]
disp_cols = [col for col in df.columns if 'Disp' in col]

X_raw = df[force_cols].values
Y_raw = df[disp_cols].values

# 【极其重要】数据标准化 Z-Score
scaler_X = StandardScaler()
scaler_Y = StandardScaler()
X_scaled = scaler_X.fit_transform(X_raw)
Y_scaled = scaler_Y.fit_transform(Y_raw)

# ✨ [新增代码] 把这两个“刻度尺”存到硬盘上！
joblib.dump(scaler_X, 'scaler_X.pkl')
joblib.dump(scaler_Y, 'scaler_Y.pkl')
print("💾 标准化缩放器 (Scalers) 已安全保存！")

# 构建时间序列的滑动窗口
def create_sequences(input_data, target_data, seq_length):
    xs, ys = [], []
    # 遍历数据，截取长度为 seq_length 的片段
    for i in range(len(input_data) - seq_length):
        x = input_data[i: i + seq_length]  # 取前 seq_length 帧的力 (也可以加上位移作为历史状态)
        y = target_data[i + seq_length]  # 预测第 seq_length+1 帧的位移
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)


X_seq, Y_seq = create_sequences(X_scaled, Y_scaled, SEQ_LENGTH)

# 转换为 PyTorch 的 Tensor
X_tensor = torch.tensor(X_seq, dtype=torch.float32)
Y_tensor = torch.tensor(Y_seq, dtype=torch.float32)

print(f"✅ 数据准备完毕！输入张量形状: {X_tensor.shape} -> (样本数, 序列长度, 特征数)")

# 划分训练集和测试集 (80% 训练，20% 测试)
train_size = int(len(X_tensor) * 0.8)
train_dataset = torch.utils.data.TensorDataset(X_tensor[:train_size], Y_tensor[:train_size])
test_dataset = torch.utils.data.TensorDataset(X_tensor[train_size:], Y_tensor[train_size:])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# ================= 3. 定义 LSTM 神经网络模型 =================
class PhysicsLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(PhysicsLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # 核心 LSTM 层 (batch_first=True 表示输入张量的第一个维度是 batch_size)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)

        # 全连接层：把 LSTM 的高维隐藏状态，映射回咱们的几千列位移输出
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # 初始化隐藏状态 (h0) 和细胞状态 (c0)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)

        # 前向传播 LSTM
        # out 包含了所有时间步的输出，我们只需要最后一个时间步的输出去预测未来
        out, _ = self.lstm(x, (h0, c0))

        # 提取最后一个时间步 out[:, -1, :] 并送入全连接层
        predictions = self.fc(out[:, -1, :])
        return predictions


# 实例化模型
input_dim = X_tensor.shape[2]  # 输入维度：所有节点的力
output_dim = Y_tensor.shape[1]  # 输出维度：所有节点的位移

model = PhysicsLSTM(input_size=input_dim, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, output_size=output_dim).to(
    device)

# 定义损失函数 (均方误差) 和优化器 (Adam)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ================= 4. 训练循环区 =================
print("\n🔥 开始训练神经网络...")
start_time = time.time()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for batch_X, batch_Y in train_loader:
        batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)

        # 1. 清空上一步的梯度
        optimizer.zero_grad()

        # 2. 前向传播：让 AI 预测
        outputs = model(batch_X)

        # 3. 计算误差 (Loss)
        loss = criterion(outputs, batch_Y)

        # 4. 反向传播：计算梯度
        loss.backward()

        # 5. 更新权重
        optimizer.step()

        total_loss += loss.item()

    # 每 10 轮在测试集上评估一次
    if (epoch + 1) % 10 == 0 or epoch == 0:
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for val_X, val_Y in test_loader:
                val_X, val_Y = val_X.to(device), val_Y.to(device)
                val_outputs = model(val_X)
                test_loss += criterion(val_outputs, val_Y).item()

        avg_train_loss = total_loss / len(train_loader)
        avg_test_loss = test_loss / len(test_loader)
        print(f"Epoch [{epoch + 1}/{EPOCHS}] | Train Loss: {avg_train_loss:.6f} | Test Loss: {avg_test_loss:.6f}")

print(f"🎉 训练完成！总耗时: {time.time() - start_time:.2f} 秒")

# ================= 5. 保存模型 =================
torch.save(model.state_dict(), 'physics_lstm_model.pth')
print("💾 模型权重已保存至 'physics_lstm_model.pth'")