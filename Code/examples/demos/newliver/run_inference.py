import torch
import torch.nn as nn
import numpy as np
import joblib

# ================= 1. 搬运你的模型结构 =================
INPUT_SIZE = 3501
HIDDEN_SIZE = 128  # 这里的数字必须与训练时完全一致
NUM_LAYERS = 2
OUTPUT_SIZE = 3501

class PhysicsLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(PhysicsLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = PhysicsLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, OUTPUT_SIZE).to(device)


# ================= 2. 加载“AI 大脑”与“刻度尺” =================
print("🔄 正在加载模型权重与数据刻度尺...")
try:
    model.load_state_dict(torch.load('physics_lstm_model.pth', map_location=device, weights_only=True))
    scaler_X = joblib.load('scaler_X.pkl')
    scaler_Y = joblib.load('scaler_Y.pkl')
    print("✅ 大脑与刻度尺双重加载成功！")
except Exception as e:
    print(f"❌ 加载失败，请检查文件是否存在: {e}")
    exit()

model.eval()  # 🚨 极其重要：开启考试模式，关闭随机失忆 (Dropout)


# ================= 3. 准备考题 (真实的物理受力) =================
print("\n📝 准备测试数据...")
# 假设这是你在真实世界想要施加的力：连续 10 帧，每帧 3501 个特征
real_input_force = np.zeros((10, 3501), dtype=np.float32)

# 模拟：在第 10 帧的末尾几个节点上，狠狠地拉一下（施加 -150 的真实物理拉力）
real_input_force[-1, -10:] = -150.0

# ⚠️ 核心操作 1：用 scaler_X 把真实的物理力“压缩”成 AI 认识的比例
scaled_input_force = scaler_X.transform(real_input_force)

# 把 Numpy 数组转成 PyTorch Tensor，并增加 Batch 维度变成 [1, 10, 3501]
input_tensor = torch.tensor(scaled_input_force, dtype=torch.float32).unsqueeze(0).to(device)


# ================= 4. AI 闭卷极速推演 =================
with torch.no_grad():
    print("🚀 AI 开始极速推演...")
    # 此时算出来的是压缩版的假位移
    prediction_scaled = model(input_tensor)


# ================= 5. 解压缩：提取真实物理坐标 =================
prediction_numpy = prediction_scaled.cpu().numpy()

# ⚠️ 核心操作 2：用 scaler_Y 把假数据“撑回”真实的物理形变坐标！
real_displacement = scaler_Y.inverse_transform(prediction_numpy)

print("\n🎉 真实的物理位移恢复成功！")
print(f"输出数据形状: {real_displacement.shape}")
print("-" * 50)
print(f"📍 悬臂梁最开头的 5 个节点形变坐标 (x, y, z): \n{real_displacement[0, :15]}")