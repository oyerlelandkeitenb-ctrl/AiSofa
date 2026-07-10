import sys
import os
import torch
import torch.nn as nn
import numpy as np
from sklearn.decomposition import PCA
import joblib
import math
import time

# ================= 1. 环境配置 =================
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

# ================= 2. 唤醒顶刊版 AI 大脑 =================
print("🧠 正在加载 PCA 降维刻度尺...")
try:
    pca_X = joblib.load(os.path.join(BASE_DIR, 'pca_X_model.pkl'))
    pca_Y = joblib.load(os.path.join(BASE_DIR, 'pca_Y_model.pkl'))
except FileNotFoundError:
    print("❌ 找不到 PCA 模型，请确保文件存在于当前脚本目录下！")
    sys.exit(1)

# 获取动态维度
input_pca_dim = pca_X.components_.shape[0]
output_pca_dim = pca_Y.components_.shape[0]
print(f"📐 成功读取 PCA 维度: 输入 {input_pca_dim} 维，输出 {output_pca_dim} 维")


class PCALSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(PCALSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = PCALSTM(input_size=input_pca_dim, hidden_size=128, num_layers=2, output_size=output_pca_dim).to(device)

print("🚀 正在注入神经网络权重...")
model.load_state_dict(torch.load(os.path.join(BASE_DIR, 'pca_lstm_surrogate.pth'), map_location=device, weights_only=True))
model.eval()


# ================= 3. 虚实同体：数字孪生控制器 =================
class EAAITwinController(Sofa.Core.Controller):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fem_dof = kwargs.get('fem_dof')
        self.ai_dof = kwargs.get('ai_dof')

        self.frame = 0
        self.dt = 0.01

        # 提取初始状态
        self.current_ai_pos = np.array(self.ai_dof.position.value).flatten()
        self.current_ai_vel = np.zeros_like(self.current_ai_pos)

        # 构建 LSTM 需要的“时序记忆窗口” (窗口大小=5)
        self.X_history = np.zeros((5, input_pca_dim), dtype=np.float32)

    def onAnimateBeginEvent(self, event):
        # 1. 制造与训练集同分布的复合物理力
        time_sec = self.frame * self.dt
        force_y = -150.0 * math.sin(time_sec * math.pi * 2) - 50.0 * math.cos(time_sec * math.pi * 5)

        # 🔴 给传统的 FEM 引擎施加力 (绝对真理参考系)
        fem_ext_forces = np.zeros((1167, 3))
        fem_ext_forces[-20:, 1] = force_y / 20.0
        self.fem_dof.externalForce.value = fem_ext_forces.tolist()

        # ----------------------------------------------------
        # 🔵 顶刊 AI 极速推演 (自回归模式：完全不看 FEM 的脸色)
        # ----------------------------------------------------
        # 步骤 A：拼接 10503 维的庞大特征 (AI当前位置 + AI当前速度 + 外力)
        force_flat = fem_ext_forces.flatten()
        X_raw_current = np.concatenate((self.current_ai_pos, self.current_ai_vel, force_flat))

        # 步骤 B：魔法降维 (10503 -> 15 维)
        X_reduced_current = pca_X.transform(X_raw_current.reshape(1, -1))[0]

        # 步骤 C：更新记忆窗口
        self.X_history = np.roll(self.X_history, -1, axis=0)
        self.X_history[-1] = X_reduced_current

        # 步骤 D：LSTM 瞬间推演
        input_tensor = torch.tensor(self.X_history, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_reduced = model(input_tensor).cpu().numpy()

        # 步骤 E：解压缩 (15 维 -> 3501 维位移偏差)
        pred_displacement = pca_Y.inverse_transform(pred_reduced).flatten()

        # 步骤 F：更新 AI 的自我认知 (位置与速度)
        next_ai_pos = self.current_ai_pos + pred_displacement
        self.current_ai_vel = (next_ai_pos - self.current_ai_pos) / self.dt
        self.current_ai_pos = next_ai_pos

        # 注入虚幻引擎的表面皮肤
        self.ai_dof.position.value = next_ai_pos.reshape(1167, 3).tolist()

        if self.frame % 10 == 0:
            print(f"🎬 帧率: {self.frame} | 实时混合拉力: {force_y:.2f} N")

        self.frame += 1


# ================= 4. 构建 SOFA 可视化场景 =================
def createScene(rootNode):
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.IO.Mesh')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.StateContainer')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.Visual')
    rootNode.addObject('RequiredPlugin', name='Sofa.GL.Component.Rendering3D')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.LinearSolver.Iterative')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.ODESolver.Backward')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.Mass')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.SolidMechanics.FEM.Elastic')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.Topology.Container.Constant')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.Engine.Select')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.Constraint.Projective')

    rootNode.addObject('VisualStyle', displayFlags='showVisualModels showWireframe')
    mesh_path = r'E:\AiSofa\SOFA\v22.12.00\share\sofa\mesh\beam.msh'

    # 【🔴 真实物理世界 - 红色线框】
    fem_node = rootNode.addChild('FEM_GroundTruth')
    fem_node.addObject('EulerImplicitSolver', rayleighStiffness=0.1, rayleighMass=0.1)
    fem_node.addObject('CGLinearSolver', iterations=25, tolerance=1e-5)
    fem_node.addObject('MeshGmshLoader', name='loader', filename=mesh_path)
    fem_node.addObject('TetrahedronSetTopologyContainer', src='@loader', name='topo')
    fem_node.addObject('TetrahedronSetGeometryAlgorithms', template='Vec3d')
    fem_dof = fem_node.addObject('MechanicalObject', name='dof', template='Vec3d')
    fem_node.addObject('TetrahedronFEMForceField', name='FEM', youngModulus=50000, poissonRatio=0.45, method='large')
    fem_node.addObject('UniformMass', totalMass=1.0)
    fem_node.addObject('BoxROI', name='box', box=[-0.1, -0.1, -0.1, 0.1, 1.1, 1.1], drawBoxes=False)
    fem_node.addObject('FixedConstraint', indices='@box.indices')

    fem_vis = fem_node.addChild('Vis')
    fem_vis.addObject('OglModel', name='vis', src='@../loader', color='1.0 0.0 0.0 1.0')
    fem_vis.addObject('IdentityMapping', input='@../dof', output='@vis')

    # 【🔵 顶刊 AI 世界 - 蓝色半透明实体】
    ai_node = rootNode.addChild('EAAI_Prediction')
    ai_node.addObject('MeshGmshLoader', name='loader', filename=mesh_path)
    ai_dof = ai_node.addObject('MechanicalObject', name='dof', position='@loader.position')

    ai_vis = ai_node.addChild('Vis')
    ai_vis.addObject('OglModel', name='vis', src='@../loader', color='0.0 0.5 1.0 0.7')
    ai_vis.addObject('IdentityMapping', input='@../dof', output='@vis')

    # 挂载最强大脑
    rootNode.addObject(EAAITwinController(name="AI_Controller", fem_dof=fem_dof, ai_dof=ai_dof))

    return rootNode


print("🚀 启动 EAAI 级别数字孪生引擎...")
root = Sofa.Core.Node('root')
createScene(root)
Sofa.Simulation.init(root)

Sofa.Gui.GUIManager.Init("EAAI PCA-LSTM Digital Twin", "qglviewer")
Sofa.Gui.GUIManager.createGUI(root, __file__)
Sofa.Gui.GUIManager.SetDimension(1280, 720)
Sofa.Gui.GUIManager.MainLoop(root)
Sofa.Gui.GUIManager.closeGUI()