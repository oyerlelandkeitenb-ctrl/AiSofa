import sys
import os
import torch
import torch.nn as nn
import numpy as np
import joblib
import math

# ================= 1. 环境配置 =================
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
HIDDEN_SIZE = 128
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
    model.load_state_dict(torch.load('physics_lstm_model.pth', map_location=device, weights_only=True))
    scaler_X = joblib.load('scaler_X.pkl')
    scaler_Y = joblib.load('scaler_Y.pkl')
except Exception as e:
    print(f"❌ 加载模型或刻度尺失败，请检查文件: {e}")
    sys.exit(1)

model.eval()


# ================= 3. 定义 SOFA 控制器 (1:1 真实物理尺度) =================
class TwinController(Sofa.Core.Controller):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fem_dof = kwargs.get('fem_dof')
        self.ai_dof = kwargs.get('ai_dof')
        self.ai_rest_pos = np.array(self.ai_dof.position.value)

        self.frame = 0
        self.force_history = np.zeros((10, 3501), dtype=np.float32)
        self.y_indices = np.arange(1, 3501, 3)

    def onAnimateBeginEvent(self, event):
        # 施加一个安全的循环力：最大到 -300 牛顿 (正弦波)
        current_force = -300.0 * math.sin((self.frame / 50.0) * math.pi)

        # ----------------------------------------------------
        # 🔴 给传统 FEM 引擎施加力 (绝对不篡改它的真实坐标)
        # ----------------------------------------------------
        fem_ext_forces = np.zeros((1167, 3))
        # 将总力平均分配到末端 20 个节点上
        fem_ext_forces[-20:, 1] = current_force / 20.0
        self.fem_dof.externalForce.value = fem_ext_forces.tolist()

        # ----------------------------------------------------
        # 🔵 给 AI 模型施加相同的力，并进行 1:1 预测
        # ----------------------------------------------------
        self.force_history = np.roll(self.force_history, -1, axis=0)
        self.force_history[-1, :] = 0
        self.force_history[-1, self.y_indices[-20:]] = current_force

        scaled_input = scaler_X.transform(self.force_history)
        input_tensor = torch.tensor(scaled_input, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            prediction = model(input_tensor)

        displacement = scaler_Y.inverse_transform(prediction.cpu().numpy()).reshape(1167, 3)

        # 注入 AI 预测的坐标 (1:1 真实物理比例)
        self.ai_dof.position.value = (self.ai_rest_pos + displacement).tolist()

        if self.frame % 10 == 0:
            print(f"🎬 帧率: {self.frame} | 当前施加拉力: {current_force:.2f} N")

        self.frame += 1


# ================= 4. 构建虚实同体的 SOFA 场景 =================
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

    # ✨ 核心视觉设置：同时显示线框和实体材质
    rootNode.addObject('VisualStyle', displayFlags='showVisualModels showWireframe')
    mesh_path = r'E:\AiSofa\SOFA\v22.12.00\share\sofa\mesh\beam.msh'

    # ================= 【🔴 真实物理世界 - 红色线框】 =================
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
    # 使用红色线框展示真实的 FEM 物理边界
    fem_vis.addObject('OglModel', name='vis', src='@../loader', color='1.0 0.0 0.0 1.0')
    fem_vis.addObject('IdentityMapping', input='@../dof', output='@vis')

    # ================= 【🔵 AI 代理世界 - 蓝色半透明实体】 =================
    ai_node = rootNode.addChild('AI_Prediction')
    ai_node.addObject('MeshGmshLoader', name='loader', filename=mesh_path)
    ai_dof = ai_node.addObject('MechanicalObject', name='dof', position='@loader.position')

    ai_vis = ai_node.addChild('Vis')
    # 使用蓝色、带有 70% 透明度 (0.7) 的材质展示 AI 的预测结果
    ai_vis.addObject('OglModel', name='vis', src='@../loader', color='0.0 0.5 1.0 0.7')
    ai_vis.addObject('IdentityMapping', input='@../dof', output='@vis')

    # ================= 挂载大脑控制器 =================
    rootNode.addObject(TwinController(name="AI_Controller", fem_dof=fem_dof, ai_dof=ai_dof))

    return rootNode


print("🚀 正在启动数字孪生对比引擎...")
root = Sofa.Core.Node('root')
createScene(root)
Sofa.Simulation.init(root)

Sofa.Gui.GUIManager.Init("AI vs FEM Digital Twin", "qglviewer")
Sofa.Gui.GUIManager.createGUI(root, __file__)
Sofa.Gui.GUIManager.SetDimension(1280, 720)
Sofa.Gui.GUIManager.MainLoop(root)
Sofa.Gui.GUIManager.closeGUI()