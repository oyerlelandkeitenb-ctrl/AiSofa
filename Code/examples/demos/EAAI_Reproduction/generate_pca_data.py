import sys
import os
import numpy as np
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


# ================= 2. 数据采集控制器 =================
class DataCollectionController(Sofa.Core.Controller):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mo = kwargs.get('mo')

        self.step = 0
        self.total_steps = 1000  # 采集 1000 帧数据

        # 用于存储庞大数据的列表
        self.positions = []
        self.velocities = []
        self.forces = []

    def onAnimateBeginEvent(self, event):
        if self.step >= self.total_steps:
            return

        # 1. 制造一个复杂的动态力 (正弦波叠加，让梁产生不规则摆动)
        time = self.step * 0.01
        force_y = -150.0 * math.sin(time * math.pi * 2) - 50.0 * math.cos(time * math.pi * 5)

        ext_forces = np.zeros((1167, 3))
        ext_forces[-20:, 1] = force_y / 20.0
        self.mo.externalForce.value = ext_forces.tolist()

        # 2. 核心：记录当前这一帧的 绝对位置、速度 和 外力
        # 论文要求输入包含位置、速度和力
        current_pos = np.array(self.mo.position.value)
        current_vel = np.array(self.mo.velocity.value)

        self.positions.append(current_pos.flatten())
        self.velocities.append(current_vel.flatten())
        self.forces.append(ext_forces.flatten())

        if self.step % 100 == 0:
            print(f"📊 正在采集数据: {self.step}/{self.total_steps} 帧...")

        self.step += 1

    def onAnimateEndEvent(self, event):
        # 当仿真结束时，保存数据
        if self.step == self.total_steps:
            print("💾 仿真结束，正在打包保存数据到 numpy 压缩包...")

            # 将列表转换为 Numpy 数组
            pos_arr = np.array(self.positions)  # 形状: (1000, 3501)
            vel_arr = np.array(self.velocities)
            force_arr = np.array(self.forces)

            # 计算位移 (Displacement = 下一帧位置 - 当前帧位置)
            # 这是论文中模型预测的目标输出 Y
            # 为了对齐，我们需要错开一帧：X 取 0~998 帧，Y 取 1~999 帧的差值

            # 构建输入特征 X (将位置、速度、力拼合在一起)
            X = np.concatenate((pos_arr[:-1], vel_arr[:-1], force_arr[:-1]), axis=1)

            # 构建目标输出 Y (下一帧位移)
            Y = pos_arr[1:] - pos_arr[:-1]

            # 保存为 npz 压缩格式（比 csv 读取快上百倍，且体积小）
            np.savez('eaai_dataset.npz', X=X, Y=Y)
            print(f"✅ 数据打包完成！文件已保存为 eaai_dataset.npz")
            print(f"   输入 X 的形状: {X.shape} (包含 位置+速度+力)")
            print(f"   输出 Y 的形状: {Y.shape} (位移偏差)")

         


# ================= 3. 构建无头 SOFA 场景 (脱机极速运行) =================
def createScene(rootNode):
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.IO.Mesh')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.StateContainer')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.LinearSolver.Iterative')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.ODESolver.Backward')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.Mass')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.SolidMechanics.FEM.Elastic')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.Topology.Container.Constant')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.Engine.Select')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.Constraint.Projective')

    rootNode.addObject('EulerImplicitSolver', rayleighStiffness=0.1, rayleighMass=0.1)
    rootNode.addObject('CGLinearSolver', iterations=25, tolerance=1e-5)

    mesh_path = r'E:\AiSofa\SOFA\v22.12.00\share\sofa\mesh\beam.msh'
    rootNode.addObject('MeshGmshLoader', name='loader', filename=mesh_path)
    rootNode.addObject('TetrahedronSetTopologyContainer', src='@loader', name='topo')
    rootNode.addObject('TetrahedronSetGeometryAlgorithms', template='Vec3d')

    mo = rootNode.addObject('MechanicalObject', name='dof', template='Vec3d')
    rootNode.addObject('TetrahedronFEMForceField', name='FEM', youngModulus=50000, poissonRatio=0.45, method='large')
    rootNode.addObject('UniformMass', totalMass=1.0)
    rootNode.addObject('BoxROI', name='box', box=[-0.1, -0.1, -0.1, 0.1, 1.1, 1.1], drawBoxes=False)
    rootNode.addObject('FixedConstraint', indices='@box.indices')

    rootNode.addObject(DataCollectionController(name="DataCollector", mo=mo))
    return rootNode


print("🚀 启动物理引擎进行极速数据生成...")
root = Sofa.Core.Node('root')
createScene(root)
Sofa.Simulation.init(root)

# 脱机循环 1000 次，不再需要 GUI 界面
for i in range(1005):
    Sofa.Simulation.animate(root, 0.01)