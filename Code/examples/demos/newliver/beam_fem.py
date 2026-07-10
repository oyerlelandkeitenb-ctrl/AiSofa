import sys
import os
import csv
import random

# ================= 1. 强行注入 SOFA 路径 =================
sofa_bin_path = r'E:\AiSofa\SOFA\v22.12.00\bin'
sofa_python3_path = r'E:\AiSofa\SOFA\v22.12.00\plugins\SofaPython3\lib\python3\site-packages'

if sofa_bin_path not in sys.path:
    sys.path.append(sofa_bin_path)
    os.environ['PATH'] = sofa_bin_path + os.pathsep + os.environ.get('PATH', '')
if sofa_python3_path not in sys.path:
    sys.path.append(sofa_python3_path)
# =========================================================

try:
    import Sofa
    import Sofa.Core
    import Sofa.Gui
except ImportError as e:
    print(f"导入 SOFA 失败，请检查路径: {e}")
    sys.exit(1)
# ================= 2. 带有动态力的节点级采集器 =================
class BeamDynamicCollector(Sofa.Core.Controller):
    def __init__(self, *args, **kwargs):
        Sofa.Core.Controller.__init__(self, *args, **kwargs)
        self.dof = kwargs.get("dof")
        self.force_field = kwargs.get("force_field")
        self.box_force = kwargs.get("box_force")
        self.step = 0
        self.filename = 'beam_node_level_dataset.csv'
        self.target_steps = 10000  # 🎯 设定小目标：1万帧

        self.file = open(self.filename, 'w', newline='')
        self.writer = csv.writer(self.file)
        self.header_written = False

    def onAnimateEndEvent(self, event):
        # 🌟 核心：每隔 50 帧，发生一次“物理突变” 🌟
        if self.step % 50 == 0:
            # 随机生成 -300 (狠狠下压) 到 +100 (向上挑起) 之间的力
            new_force_y = random.uniform(-300, 100)
            # 直接暴力修改 SOFA 引擎里的外力参数
            self.force_field.totalForce.value = [0, new_force_y, 0]
            print(f"[{self.step:05d} 帧] 💥 力的突变！切换总拉力为: {new_force_y:8.1f}")

        # 获取数据
        curr_pos = self.dof.position.value
        rest_pos = self.dof.rest_position.value

        f_val = self.force_field.totalForce.value
        fx = f_val[0][0] if isinstance(f_val[0], (list, tuple)) else f_val[0]
        fy = f_val[0][1] if isinstance(f_val[0], (list, tuple)) else f_val[1]
        fz = f_val[0][2] if isinstance(f_val[0], (list, tuple)) else f_val[2]

        force_indices = list(self.box_force.indices.value)
        num_forced_nodes = len(force_indices)

        fx_per_node = fx / num_forced_nodes if num_forced_nodes > 0 else 0.0
        fy_per_node = fy / num_forced_nodes if num_forced_nodes > 0 else 0.0
        fz_per_node = fz / num_forced_nodes if num_forced_nodes > 0 else 0.0

        # 写表头
        if not self.header_written:
            header = ['Step']
            for i in range(len(curr_pos)):
                header.extend([
                    f'Node{i}_ExtForceX', f'Node{i}_ExtForceY', f'Node{i}_ExtForceZ',
                    f'Node{i}_DispX', f'Node{i}_DispY', f'Node{i}_DispZ'
                ])
            self.writer.writerow(header)
            self.header_written = True
            print(f"🎯 疯狂数据采集模式开启！准备采集 {self.target_steps} 帧数据...")

        # 写数据
        row = [self.step]
        for i in range(len(curr_pos)):
            if i in force_indices:
                row.extend([fx_per_node, fy_per_node, fz_per_node])
            else:
                row.extend([0.0, 0.0, 0.0])

            disp_x = curr_pos[i][0] - rest_pos[i][0]
            disp_y = curr_pos[i][1] - rest_pos[i][1]
            disp_z = curr_pos[i][2] - rest_pos[i][2]
            row.extend([disp_x, disp_y, disp_z])

        self.writer.writerow(row)
        self.file.flush()
        self.step += 1

        # 🎯 达成 10000 帧时的疯狂提示
        if self.step == self.target_steps:
            print("\n" + "🔥" * 25)
            print("🚀 10000 帧终极数据集已达成！")
            print("👉 请现在【手动关闭 SOFA 窗口】，以便代码保存 CSV 文件！")
            print("🔥" * 25 + "\n")

    def close(self):
        if hasattr(self, 'file'):
            self.file.close()
            print(f"🏁 庞大的训练数据已安全着陆！文件保存在: {os.path.abspath(self.filename)}")


# ================= 3. 场景构建区 =================
def createScene(rootNode):
    rootNode.gravity = [0, -9.81, 0]
    rootNode.dt = 0.01

    rootNode.addObject('VisualStyle', displayFlags='showVisualModels showBehaviorModels showForceFields')
    rootNode.addObject('DefaultAnimationLoop')

    rootNode.addObject('RequiredPlugin', pluginName=[
        "Sofa.Component.ODESolver.Backward",
        "Sofa.Component.LinearSolver.Iterative",
        "Sofa.Component.StateContainer",
        "Sofa.Component.Topology.Container.Constant",
        "Sofa.Component.Topology.Container.Dynamic",
        "Sofa.Component.Engine.Select",
        "Sofa.Component.SolidMechanics.FEM.Elastic",
        "Sofa.Component.Mass",
        "Sofa.Component.Constraint.Projective",
        "Sofa.Component.MechanicalLoad",
        "Sofa.Component.IO.Mesh",
        "Sofa.GL.Component.Rendering3D",
        "Sofa.Component.Visual"
    ])

    rootNode.addObject('EulerImplicitSolver', name='ode_solver', rayleighStiffness=0.1, rayleighMass=0.1)
    rootNode.addObject('CGLinearSolver', name='linear_solver', iterations=25, threshold=1e-5)

    beam = rootNode.addChild('Beam')
    beam.addObject('MeshGmshLoader', name='loader', filename=r'E:\AiSofa\SOFA\v22.12.00\share\sofa\mesh\beam.msh')
    beam.addObject('TetrahedronSetTopologyContainer', src='@loader', name='topo')
    beam.addObject('MechanicalObject', name='dof', template='Vec3d')
    beam.addObject('UniformMass', totalMass=2.0)
    beam.addObject('TetrahedronFEMForceField', name='FEM', youngModulus=50000, poissonRatio=0.3, method='large')

    beam.addObject('BoxROI', name='box_fixed', box=[-0.1, -0.1, -0.1, 0.5, 2.1, 2.1], drawBoxes=True)
    beam.addObject('FixedConstraint', indices='@box_fixed.indices')

    box_force = beam.addObject('BoxROI', name='box_force', box=[9.5, -0.1, -0.1, 10.1, 2.1, 2.1], drawBoxes=True)
    # 初始力随便设，反正一启动就会被跳变力覆盖
    my_force = beam.addObject('ConstantForceField', name='my_force', indices='@box_force.indices', totalForce=[0, 0, 0],
                              showArrowSize=0.5)

    visual = beam.addChild('Visual')
    visual.addObject('OglModel', name='ogl', src='@../loader', color=[0.3, 0.6, 0.9, 1.0])
    visual.addObject('IdentityMapping', input='@../dof', output='@ogl')

    rootNode.addObject(BeamDynamicCollector(
        name="DataCollector",
        dof=beam.dof,
        force_field=my_force,
        box_force=box_force
    ))

    return rootNode


# ================= 4. 主程序启动区 =================
if __name__ == '__main__':
    root = Sofa.Core.Node("root")
    createScene(root)
    Sofa.Simulation.init(root)

    print("🚀 正在启动 SOFA 界面...")
    Sofa.Gui.GUIManager.Init("myscene", "qglviewer")
    Sofa.Gui.GUIManager.createGUI(root, __file__)
    Sofa.Gui.GUIManager.SetDimension(1080, 800)

    Sofa.Gui.GUIManager.MainLoop(root)

    if root.DataCollector:
        root.DataCollector.close()

    Sofa.Gui.GUIManager.closeGUI()