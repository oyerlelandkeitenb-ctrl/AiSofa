import sys
import os
import torch
import torch.nn as nn
import numpy as np
import joblib

# ================= 1. 环境配置 (保证 SOFA 能正常启动) =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

sofa_bin_path = r'E:\AiSofa\SOFA\v22.12.00\bin'
sofa_python3_path = r'E:\AiSofa\SOFA\v22.12.00\plugins\SofaPython3\lib\python3\site-packages'

if sofa_bin_path not in sys.path:
    sys.path.append(sofa_bin_path)
    os.environ['PATH'] = sofa_bin_path + os.pathsep + os.environ.get('PATH', '')
if sofa_python3_path not in sys.path:
    sys.path.append(sofa_python3_path)

import Sofa
import Sofa.Core
import Sofa.Gui

# ================= 2. 召唤 AI 大脑 =================
INPUT_SIZE = 3501
HIDDEN_SIZE = 128  # 保持与你训练时一致
NUM_LAYERS = 2
OUTPUT_SIZE = 3501


class PhysicsLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(PhysicsLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = PhysicsLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, OUTPUT_SIZE).to(device)

print("🧠 正在唤醒 AI 物理引擎...")
try:
    model.load_state_dict(torch.load(os.path.join(BASE_DIR, 'physics_lstm_model.pth'), map_location=device, weights_only=True))
    scaler_X = joblib.load(os.path.join(BASE_DIR, 'scaler_X.pkl'))
    scaler_Y = joblib.load(os.path.join(BASE_DIR, 'scaler_Y.pkl'))
except Exception as e:
    print(f"❌ 加载模型或刻度尺失败: {e}")
    sys.exit(1)

model.eval()

# ================= 3. AI 瞬间推演形变 =================
real_input_force = np.zeros((10, 3501), dtype=np.float32)

# 🚨 核心修复：精准定位 Y 轴索引 (特征排列为 X, Y, Z, X, Y, Z...)
y_indices = np.arange(1, 3501, 3)

# 在悬臂梁最末端的 20 个节点的 Y 轴上，施加 -150 的物理拉力
real_input_force[-1, y_indices[-20:]] = -150.0

# 数据压缩与 Tensor 转换
scaled_input = scaler_X.transform(real_input_force)
input_tensor = torch.tensor(scaled_input, dtype=torch.float32).unsqueeze(0).to(device)

with torch.no_grad():
    prediction_scaled = model(input_tensor)

# 数据解压与形状还原
prediction_numpy = prediction_scaled.cpu().numpy()
real_displacement = scaler_Y.inverse_transform(prediction_numpy)  # 形状: (1, 3501)

# ⭐️ 核心魔法：把平铺的 3501 个数字，折叠成 1167 个 (x, y, z) 坐标对
displacement_matrix = real_displacement.reshape(1167, 3)
print("✨ AI 推演完毕！耗时不到 0.01 秒。")


# ================= 4. 构建轻量级 SOFA 场景并展示 =================
def create_visualization_scene(rootNode):
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.IO.Mesh')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.StateContainer')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.Visual')
    rootNode.addObject('RequiredPlugin', name='Sofa.GL.Component.Rendering3D')

    # 开启线框和视觉渲染
    rootNode.addObject('VisualStyle', displayFlags='showVisualModels showWireframe')

    # 加载原始网格
    mesh_path = r'E:\AiSofa\SOFA\v22.12.00\share\sofa\mesh\beam.msh'
    rootNode.addObject('MeshGmshLoader', name='loader', filename=mesh_path)

    # 创建物理节点容器
    mo = rootNode.addObject('MechanicalObject', name='dof', position='@loader.position')

    # 加上蓝色的视觉皮肤
    visual = rootNode.addChild('VisualModel')
    visual.addObject('OglModel', name='vis', src='@../loader', color='0.2 0.6 1.0 1.0')
    visual.addObject('IdentityMapping', input='@../dof', output='@vis')

    return mo


print("🚀 正在启动 3D 视觉投影...")

# 注意：这里去掉了 Sofa.Init(sys.argv)
root = Sofa.Core.Node('root')
mo = create_visualization_scene(root)
Sofa.Simulation.init(root)

# ================= 5. 最激动人心的一步：注入 AI 的灵魂 =================
# 获取网格的原始静止坐标
rest_positions = np.array(mo.position.value)

# 🚨 加上一个“视觉放大器”！把肉眼看不见的微小形变，强行放大 50 倍！
magnification = 50.0
new_positions = rest_positions + (displacement_matrix * magnification)
# 强行覆盖回 SOFA 节点中
mo.position.value = new_positions.tolist()

# 启动图形界面
print("🎉 画面已生成！你可以用鼠标旋转视角查看 AI 算出的弯曲悬臂梁。")
Sofa.Gui.GUIManager.Init("AI Physics Viewer", "qglviewer")
Sofa.Gui.GUIManager.createGUI(root, __file__)
Sofa.Gui.GUIManager.SetDimension(1024, 768)
Sofa.Gui.GUIManager.MainLoop(root)
Sofa.Gui.GUIManager.closeGUI()