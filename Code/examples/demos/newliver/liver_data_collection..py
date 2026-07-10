import sys
import os
import csv  # 用于保存数据

# ================= 1. 环境配置区 =================
sofa_bin_path = r'E:\AiSofa\SOFA\v22.12.00\bin'
sofa_python3_path = r'E:\AiSofa\SOFA\v22.12.00\plugins\SofaPython3\lib\python3\site-packages'

if sofa_bin_path not in sys.path:
    sys.path.append(sofa_bin_path)
    os.environ['PATH'] = sofa_bin_path + os.pathsep + os.environ.get('PATH', '')
if sofa_python3_path not in sys.path:
    sys.path.append(sofa_python3_path)

try:
    import Sofa
    import Sofa.Core
    import Sofa.Gui
except ImportError as e:
    print(f"导入 SOFA 失败: {e}")
    sys.exit(1)


# ================= 2. 数据采集控制器 =================
class LiverDataCollector(Sofa.Core.Controller):
    def __init__(self, *args, **kwargs):
        Sofa.Core.Controller.__init__(self, *args, **kwargs)
        self.dof = kwargs.get("dof")  # 物理层的 MechanicalObject
        self.step = 0
        self.filename = 'liver_data_collection.csv'

        # 初始化 CSV 文件并写入表头
        self.file = open(self.filename, 'w', newline='')
        self.writer = csv.writer(self.file)

        # 假设物理层有 N 个节点，表头格式为：Step, x0, y0, z0, x1, y1, z1 ...
        # 注意：这里在 init 时还拿不到具体的节点数，我们将在第一帧写入表头
        self.header_written = False

    def onAnimateEndEvent(self, event):
        # 每一帧仿真结束时执行
        positions = self.dof.position.value  # 获取所有物理节点的当前坐标

        if not self.header_written:
            # 根据实际节点数生成表头
            header = ['Step']
            for i in range(len(positions)):
                header.extend([f'x{i}', f'y{i}', f'z{i}'])
            self.writer.writerow(header)
            self.header_written = True
            print(f"✅ 开始采集：物理层节点总数 = {len(positions)}")

        # 将当前步的所有坐标展平并写入
        row = [self.step]
        for p in positions:
            row.extend([p[0], p[1], p[2]])
        self.writer.writerow(row)

        self.step += 1
        if self.step % 100 == 0:
            print(f"📊 已采集 {self.step} 帧数据...")

    def close(self):
        # 仿真关闭时确保文件保存
        if hasattr(self, 'file'):
            self.file.close()
            print(f"🏁 数据采集完成，文件已保存至: {os.path.abspath(self.filename)}")


# ================= 3. 场景构建区 =================
def createScene(rootNode):
    rootNode.gravity = [0, -9.81, 0]
    rootNode.dt = 0.01

    rootNode.addObject('VisualStyle', displayFlags='showVisualModels')
    rootNode.addObject('DefaultAnimationLoop')

    rootNode.addObject('RequiredPlugin', pluginName=[
        "Sofa.Component.ODESolver.Backward",
        "Sofa.Component.LinearSolver.Iterative",
        "Sofa.Component.StateContainer",
        "Sofa.Component.Topology.Container.Constant",
        "Sofa.Component.Topology.Container.Dynamic",
        "Sofa.Component.Engine.Select",
        "Sofa.Component.SolidMechanics.FEM.Elastic",
        "Sofa.Component.SolidMechanics.FEM.HyperElastic",
        "Sofa.Component.Mass",
        "Sofa.Component.Constraint.Projective",
        "Sofa.Component.IO.Mesh",
        "Sofa.GL.Component.Rendering3D",
        "Sofa.Component.Visual",
        "Sofa.Component.Setting",
        "Sofa.Component.Mapping.Linear",
        "Sofa.GL.Component.Shader"
    ])

    # 光照系统
    rootNode.addObject('LightManager')
    rootNode.addObject('DirectionalLight', direction=[-1, -1, -0.5], color=[1, 1, 1, 1])
    rootNode.addObject('DirectionalLight', direction=[1, 1, 1], color=[0.3, 0.3, 0.3, 1])

    rootNode.addObject('EulerImplicitSolver', name='ode_solver', rayleighStiffness=0.1, rayleighMass=0.1)
    rootNode.addObject('CGLinearSolver', name='linear_solver', iterations=100, threshold=1e-5)

    # --- 物理层 ---
    physics = rootNode.addChild('Physics')
    physics.addObject('MeshGmshLoader', name='loader', filename=r'E:\AiSofa\SOFA\v22.12.00\share\sofa\mesh\liver2.msh')
    physics.addObject('TetrahedronSetTopologyContainer', src='@loader', name='topo')
    physics.addObject('MechanicalObject', name='dof', template='Vec3d')
    physics.addObject('UniformMass', totalMass=1.5)
    physics.addObject('TetrahedronHyperelasticityFEMForceField', name='FEM', ParameterSet=[50000, 0.45],
                      materialName='NeoHookean')
    physics.addObject('BoxROI', name='box', box=[-10, -10, -10, -4, 10, 10], drawBoxes=False)
    physics.addObject('FixedConstraint', indices='@box.indices')

    # --- 视觉层 ---
    visual = physics.addChild('Visual')
    visual.addObject('MeshGmshLoader', name='loader_vis',
                     filename=r'E:\AiSofa\SOFA\v22.12.00\share\sofa\mesh\liver_fine.msh')
    visual.addObject('OglModel', name='ogl', src='@loader_vis',
                     material="Default Diffuse 1 0.75 0.15 0.15 1 Ambient 1 0.2 0.05 0.05 1 Specular 1 0.8 0.8 0.8 1 Shininess 1 60")
    visual.addObject('BarycentricMapping', input='@../dof', output='@ogl')

    # ✨ ✨ 【核心】将数据采集控制器加入场景 ✨ ✨
    # 它会实时监视 physics.dof (物理层节点) 的位移
    rootNode.addObject(LiverDataCollector(name="Collector", dof=physics.dof))

    return rootNode


# ================= 4. 主程序启动区 =================
if __name__ == '__main__':
    root = Sofa.Core.Node("root")
    createScene(root)
    Sofa.Simulation.init(root)

    print("正在启动仿真并开始采集数据...")
    Sofa.Gui.GUIManager.Init("liver_collection", "qglviewer")
    Sofa.Gui.GUIManager.createGUI(root, __file__)
    Sofa.Gui.GUIManager.SetDimension(1080, 800)
    Sofa.Gui.GUIManager.MainLoop(root)

    # 记得在界面关闭后手动调用采集器的关闭方法以保存文件
    if root.Collector:
        root.Collector.close()

    Sofa.Gui.GUIManager.closeGUI()