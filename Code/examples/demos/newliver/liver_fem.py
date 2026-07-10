import sys
import os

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
    print(f"导入 SOFA 失败，请检查路径: {e}")
    sys.exit(1)


# ================= 2. 场景构建区 =================
def createScene(rootNode):
    # --- 基础物理世界设置 ---
    rootNode.gravity = [0, -9.81, 0]
    rootNode.dt = 0.01

    # 强制显示精美的视觉模型表面
    rootNode.addObject('VisualStyle', displayFlags='showVisualModels')
    rootNode.addObject('DefaultAnimationLoop')

    # --- 插件加载库 ---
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
        "Sofa.Component.Mapping.Linear",  # 用于缝合骨架与皮肤的核心插件
        "Sofa.GL.Component.Shader"  # ✨ 修复报错的关键：加载高级光照与材质插件 ✨
    ])

    # ✨ ✨ 【全局光照系统】让表面产生水润高光 ✨ ✨
    rootNode.addObject('LightManager')
    # 主光源：从斜上方打下来的纯白强光，激发高光
    rootNode.addObject('DirectionalLight', direction=[-1, -1, -0.5], color=[1, 1, 1, 1])
    # 辅光源：柔和的环境补光，防止背光面死黑
    rootNode.addObject('DirectionalLight', direction=[1, 1, 1], color=[0.3, 0.3, 0.3, 1])

    # --- 核心求解器 ---
    rootNode.addObject('EulerImplicitSolver', name='ode_solver', rayleighStiffness=0.1, rayleighMass=0.1)
    rootNode.addObject('CGLinearSolver', name='linear_solver', iterations=100, threshold=1e-5)

    # ---------------------------------------------------------
    # 🦴 第一层：物理层 (底层力学骨架，只负责挨揍和下垂)
    # 使用 181 节点的低精度网格保证计算极速流畅
    # ---------------------------------------------------------
    physics = rootNode.addChild('Physics')
    physics.addObject('MeshGmshLoader', name='loader', filename=r'E:\AiSofa\SOFA\v22.12.00\share\sofa\mesh\liver2.msh')
    physics.addObject('TetrahedronSetTopologyContainer', src='@loader', name='topo')
    physics.addObject('MechanicalObject', name='dof', template='Vec3d')
    physics.addObject('UniformMass', totalMass=1.5)

    # 超弹性力场 (50kPa 刚度，模拟真实软组织)
    physics.addObject('TetrahedronHyperelasticityFEMForceField', name='FEM', ParameterSet=[50000, 0.45],
                      materialName='NeoHookean')

    # 悬挂固定点
    physics.addObject('BoxROI', name='box', box=[-10, -10, -10, -4, 10, 10], drawBoxes=False)
    physics.addObject('FixedConstraint', indices='@box.indices')

    # ---------------------------------------------------------
    # 👗 第二层：视觉层 (高精度皮肤，负责貌美如花)
    # ---------------------------------------------------------
    visual = physics.addChild('Visual')

    # 【注意】换成了 MeshVTKLoader，并且读取的是真实的 liver.vtk
    visual.addObject('MeshVTKLoader', name='loader_vis',
                     filename=r'E:\AiSofa\SOFA\v22.12.00\share\sofa\mesh\liver.vtk')

    visual.addObject('OglModel', name='ogl', src='@loader_vis',
                     material="Default Diffuse 1 0.75 0.15 0.15 1 Ambient 1 0.2 0.05 0.05 1 Specular 1 0.8 0.8 0.8 1 Shininess 1 60")
    visual.addObject('BarycentricMapping', input='@../dof', output='@ogl')
    # ---------------------------------------------------------
    # 📊 数据统计打印区
    # ---------------------------------------------------------
    # 读取物理层的节点和四面体数量
    phys_nodes = len(physics.topo.position.value)
    phys_tetras = len(physics.topo.tetrahedra.value)

    # 读取视觉层皮肤的节点数量
    vis_nodes = len(visual.loader_vis.position.value)

    print("\n" + "=" * 45)
    print("🌟 肝脏双层架构数据统计 (最终完美光照版) 🌟")
    print(f"🦴 物理层 (力学计算): {phys_nodes} 个节点, {phys_tetras} 个四面体单元")
    print(f"👗 视觉层 (高清皮肤): {vis_nodes} 个节点")
    print("=" * 45 + "\n")

    return rootNode


# ================= 3. 主程序启动区 =================
if __name__ == '__main__':
    root = Sofa.Core.Node("root")
    createScene(root)

    Sofa.Simulation.init(root)

    print("正在启动 SOFA 界面...")
    Sofa.Gui.GUIManager.Init("myscene", "qglviewer")
    Sofa.Gui.GUIManager.createGUI(root, __file__)
    Sofa.Gui.GUIManager.SetDimension(1080, 800)
    Sofa.Gui.GUIManager.MainLoop(root)
    Sofa.Gui.GUIManager.closeGUI()