import sys
import os
import torch
import torch.nn as nn
import numpy as np
import joblib
import math
from torchdiffeq import odeint

# ================= 1. 终极环境劫持 =================
SOFA_ROOT = r"E:\AiSofa\SOFA\v22.12.00"
SOFA_BIN = os.path.join(SOFA_ROOT, "bin")
SOFAPYTHON3_ROOT = os.path.join(SOFA_ROOT, r"plugins\SofaPython3")
SOFA_SITE_PACKAGES = os.path.join(SOFAPYTHON3_ROOT, r"lib\python3\site-packages")
SOFA_PLUGINS_BIN = os.path.join(SOFAPYTHON3_ROOT, "bin")

os.environ['SOFA_ROOT'] = SOFA_ROOT
os.environ['SOFAPYTHON3_ROOT'] = SOFAPYTHON3_ROOT

for p in [SOFA_BIN, SOFA_SITE_PACKAGES, SOFA_PLUGINS_BIN]:
    if p not in sys.path:
        sys.path.append(p)
os.environ['PATH'] = SOFA_BIN + os.pathsep + SOFA_PLUGINS_BIN + os.pathsep + os.environ.get('PATH', '')

import Sofa
import Sofa.Core
import Sofa.Gui
import Sofa.Simulation

# ================= 2. 唤醒顶刊 Neural ODE (PINODE) 大脑 =================
print("🧠 正在加载 PINODE 大脑与 PCA 降维模型...")
current_dir = os.path.dirname(os.path.abspath(__file__))

# 💡 强制创建用于给 ParaView 出图的 export 文件夹
export_dir = os.path.join(current_dir, 'export')
os.makedirs(export_dir, exist_ok=True)

try:
    pca_X = joblib.load(os.path.join(current_dir, 'pca_X_model.pkl'))
    pca_Y = joblib.load(os.path.join(current_dir, 'pca_Y_model.pkl'))
except FileNotFoundError:
    print("❌ 找不到 PCA 模型，请确保 pca_X_model.pkl 在同一目录下！")
    sys.exit(1)


class ODEFunc(nn.Module):
    def __init__(self, latent_dim):
        super(ODEFunc, self).__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, 10), nn.Tanh(), nn.Linear(10, latent_dim))

    def forward(self, t, y):
        return self.net(y)


class PCANeuralODE(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(PCANeuralODE, self).__init__()
        self.ode_func = ODEFunc(input_dim)
        self.fc = nn.Linear(input_dim, output_dim)
        self.register_buffer('integration_time', torch.tensor([0.0, 1.0]).float())

    def forward(self, x):
        out = odeint(self.ode_func, x, self.integration_time, method='euler', options={'step_size': 0.1})
        return self.fc(out[-1])


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = PCANeuralODE(input_dim=pca_X.n_components_, output_dim=pca_Y.n_components_).to(device)
model_path = os.path.join(current_dir, 'node_pca_surrogate.pth')
model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
model.eval()


# ================= 3. 虚实同体：数字孪生控制器 =================
class EAAITwinController(Sofa.Core.Controller):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fem_dof = kwargs.get('fem_dof')
        self.ai_dof = kwargs.get('ai_dof')
        self.frame = 0
        self.rest_pos = None

    def onAnimateBeginEvent(self, event):
        if self.rest_pos is None:
            self.rest_pos = np.array(self.fem_dof.position.value)
            self.current_ai_pos = np.array(self.ai_dof.position.value).flatten()
            self.current_ai_vel = np.zeros_like(self.current_ai_pos)

        time_sec = self.frame * 0.01
        # 施加随时间变化的动态拉力
        force_y = -150.0 * math.sin(time_sec * math.pi * 2) - 50.0 * math.cos(time_sec * math.pi * 5)

        # 🔴 FEM 引擎施加外力
        fem_ext_forces = np.zeros((1167, 3))
        fem_ext_forces[-20:, 1] = force_y / 20.0
        self.fem_dof.externalForce.value = fem_ext_forces.tolist()

        # 🔵 Neural ODE 极速推演
        force_flat = fem_ext_forces.flatten()
        X_reduced_current = \
        pca_X.transform(np.concatenate((self.current_ai_pos, self.current_ai_vel, force_flat)).reshape(1, -1))[0]

        with torch.no_grad():
            pred_reduced = model(
                torch.tensor(X_reduced_current, dtype=torch.float32).unsqueeze(0).to(device)).cpu().numpy()

        pred_displacement = pca_Y.inverse_transform(pred_reduced).flatten()
        next_ai_pos = self.current_ai_pos + pred_displacement

        self.current_ai_vel = (next_ai_pos - self.current_ai_pos) / 0.01
        self.current_ai_pos = next_ai_pos
        self.ai_dof.position.value = next_ai_pos.reshape(1167, 3).tolist()

        if self.frame % 10 == 0:
            print(f"🎬 帧率: {self.frame} | 拉力: {force_y:.2f} N | 正在导出 GT 和 PINODE 数据到 export 文件夹...")
        self.frame += 1


# ================= 4. 构建 SOFA 可视化场景 =================
def createScene(rootNode):
    # 加载必须的插件
    rootNode.addObject('RequiredPlugin', pluginName=[
        'Sofa.Component',
        'Sofa.GL.Component.Rendering3D',
        'Sofa.GUI.Component',
        'Sofa.Component.IO.Mesh'
    ])

    # 动画与显示循环
    rootNode.addObject('DefaultVisualManagerLoop')
    rootNode.addObject('DefaultAnimationLoop')
    rootNode.addObject('DefaultPipeline')
    rootNode.addObject('BruteForceBroadPhase')
    rootNode.addObject('BVHNarrowPhase')
    rootNode.addObject('LocalMinDistance', alarmDistance=2, contactDistance=0.5)
    rootNode.addObject('DefaultContactManager', response='FrictionContactConstraint')

    # 💡 开启视窗里的模型和线框显示，这样你就不会看到空窗口了！
    rootNode.addObject('VisualStyle', displayFlags='showVisualModels showWireframe')

    mesh_path = r"E:\AiSofa\SOFA\v22.12.00\share\sofa\mesh\beam.msh"
    # 强制绑定绝对路径，并转为 SOFA 认识的正斜杠
    gt_export = os.path.join(export_dir, 'GT_beam').replace('\\', '/')
    ai_export = os.path.join(export_dir, 'PINODE_beam').replace('\\', '/')

    # 【🔴 真实物理世界 (GT)】
    fem_node = rootNode.addChild('GT')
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

    # 录像机 1：监听模式开启
    fem_node.addObject('VTKExporter', name='vtk_gt', filename=gt_export, edges=True, tetras=True,
                       position='@dof.position', exportEveryNumberOfSteps=10, listening=True)

    # 渲染器 1：红色纯线框
    fem_vis = fem_node.addChild('Vis')
    fem_vis.addObject('OglModel', name='vis', src='@../loader', color=[1.0, 0.0, 0.0, 1.0])
    fem_vis.addObject('IdentityMapping', input='@../dof', output='@vis')

    # 【🔵 顶刊 AI 预测世界 (PINODE)】
    ai_node = rootNode.addChild('PINODE')
    ai_node.addObject('MeshGmshLoader', name='loader', filename=mesh_path)
    ai_node.addObject('TetrahedronSetTopologyContainer', src='@loader', name='topo')
    ai_node.addObject('TetrahedronSetGeometryAlgorithms', template='Vec3d')
    ai_dof = ai_node.addObject('MechanicalObject', name='dof', position='@loader.position')

    # 录像机 2：监听模式开启
    ai_node.addObject('VTKExporter', name='vtk_ai', filename=ai_export, edges=True, tetras=True,
                      position='@dof.position', exportEveryNumberOfSteps=10, listening=True)

    # 渲染器 2：蓝色半透明
    ai_vis = ai_node.addChild('Vis')
    ai_vis.addObject('OglModel', name='vis', src='@../loader', color=[0.0, 0.5, 1.0, 0.6])
    ai_vis.addObject('IdentityMapping', input='@../dof', output='@vis')

    # 挂载控制器
    rootNode.addObject(EAAITwinController(name="AI_Controller", fem_dof=fem_dof, ai_dof=ai_dof))
    return rootNode


# ================= 5. 启动器 =================
if __name__ == '__main__':
    print("🚀 启动 PINODE 数字孪生引擎 (可视 + 自动导出版)...")
    root = Sofa.Core.Node('root')
    createScene(root)
    Sofa.Simulation.init(root)

    Sofa.Gui.GUIManager.Init("Neural ODE Digital Twin", "qglviewer")
    Sofa.Gui.GUIManager.createGUI(root, __file__)
    Sofa.Gui.GUIManager.SetDimension(1024, 768)
    Sofa.Gui.GUIManager.MainLoop(root)
    Sofa.Gui.GUIManager.closeGUI()