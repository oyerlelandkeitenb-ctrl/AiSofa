# Demo 说明

当前这个目录下保留了两个主要演示项目：

- EAAI_Reproduction
- newliver

它们分别用于展示基于 SOFA + PyTorch 的 AI 预测与可视化流程。

## 1. 项目内容

### EAAI_Reproduction
这个目录下的脚本主要用于演示：
- 使用 PCA 对高维状态进行降维
- 使用 LSTM 模型做时序预测
- 将预测结果映射回 SOFA 场景中的网格变形
- 通过可视化界面展示“真实 FEM”与“AI 预测”的对比效果

主要入口文件：
- eaai_visualizer.py：主可视化入口
- eaai_visualizer_ODE.py：ODE 版本入口
- generate_pca_data.py：用于生成 PCA 训练数据

### newliver
这个目录下的脚本主要用于演示：
- 使用 LSTM 对力学响应进行预测
- 将预测结果映射到梁结构的节点位移
- 通过 SOFA 可视化展示 AI 推演后的形变效果

主要入口文件：
- ai_visualizer.py：主可视化入口
- beam_fem.py：用于生成训练数据或基础 FEM 场景
- train_lstm.py：训练 LSTM 模型
- run_inference.py：执行推理流程

## 2. 运行前准备

请确保以下环境已配置好：
- Python 环境已安装
- SOFA 环境已正确安装
- 依赖包包括：torch、numpy、joblib、scikit-learn

本项目中默认使用的 SOFA 路径为：
- E:\AiSofa\SOFA\v22.12.00

## 3. 如何运行

### 在 VS Code 中运行
1. 打开 VS Code 终端
2. 进入项目根目录：
   - cd D:\AiSofa
3. 执行对应脚本：

EAAI：
- & E:/Anaconda/anaconda/envs/DEEp/python.exe D:/AiSofa/Code/examples/demos/EAAI_Reproduction/eaai_visualizer.py

newliver：
- & E:/Anaconda/anaconda/envs/DEEp/python.exe D:/AiSofa/Code/examples/demos/newliver/ai_visualizer.py

ODE 版本：
- & E:/Anaconda/anaconda/envs/DEEp/python.exe D:/AiSofa/Code/examples/demos/EAAI_Reproduction/eaai_visualizer_ODE.py

## 4. 说明

这些脚本中做了一个关键处理：
- 会先根据脚本自身所在目录加载模型文件和数据文件
- 这样即使你从项目根目录或其他目录启动，也不会因为当前工作目录不同而找不到文件

## 5. 常见问题

### 1）提示找不到模型文件
请确认以下文件确实存在：
- EAAI_Reproduction 下的：
  - pca_X_model.pkl
  - pca_Y_model.pkl
  - pca_lstm_surrogate.pth
- newliver 下的：
  - physics_lstm_model.pth
  - scaler_X.pkl
  - scaler_Y.pkl

### 2）SOFA 启动失败
请检查 SOFA 安装路径是否正确，尤其是：
- E:\AiSofa\SOFA\v22.12.00

### 3）界面没有弹出
请确认 GUI 环境正常，并确保没有被其他程序占用。

## 6. 备注

这些脚本主要是演示流程，重点在于：
- 数据预处理
- 模型加载
- 物理场景构建
- 结果可视化

如果你后续想继续开发，可以把这些脚本扩展成更完整的训练、推理和交互流程。
