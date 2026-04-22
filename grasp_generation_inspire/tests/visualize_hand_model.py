"""
Last modified date: 2023.02.23
Author: Jialiang Zhang
Description: visualize hand model using plotly.graph_objects
"""

# 导入必要的库
import os
import sys

print("Current script directory:", os.path.dirname(__file__))

# 更改工作目录为脚本文件所在的目录
# 要在DexGraspNet-main目录下运行，如果在grasp_generation目录下运行只能得到tests
os.chdir(os.path.dirname(os.path.dirname(__file__)))
# 将当前目录添加到系统路径中
sys.path.append(os.path.realpath('.'))

# 导入第三方和自定义模块
import numpy as np
import torch
import trimesh as tm  # 用于处理3D网格
import transforms3d  # 用于旋转矩阵转换
import plotly.graph_objects as go  # 用于3D图形的可视化
from utils.hand_model import HandModel  # 手部模型

# 设置随机种子
torch.manual_seed(1)

# 设置环境变量以避免冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# 主函数
if __name__ == '__main__':
    # 设置设备为CPU
    device = torch.device('cpu')

    # 创建手部模型
    hand_model = HandModel(
        mjcf_path='inspire3rmj/inspire_hand_r_obj.xml',
        mesh_path='inspire3rmj/meshes_obj',
        contact_points_path='inspire3rmj/contact_points.json',
        penetration_points_path='inspire3rmj/penetration_points.json',
        n_surface_points=2000,  # 设置手部模型的表面点数量
        device=device
    )

    print(f"Number of DOFs: {hand_model.n_dofs}")

    # 设置关节角度（示例手部姿态）
    joint_angles = torch.tensor([
        # # 拇指 - 4个关节
        # 0.5, 0.3, 0.6, 0.4,
        # # 食指 - 2个关节
        # 0.8, 0.7,
        # # 中指 - 2个关节
        # 0.8, 0.7,
        # # 无名指 - 2个关节
        # 0.8, 0.7,
        # # 小指 - 2个关节
        # 0.8, 0.7

         # 拇指 - 4个关节
        0, 0, 0, 0,
        # 食指 - 2个关节
        0, 0,
        # 中指 - 2个关节
        0, 0,
        # 无名指 - 2个关节
        0., 0,
        # 小指 - 2个关节
        0, 0
    ], dtype=torch.float, device=device)

    # 设置手部旋转矩阵
    rotation = torch.tensor(transforms3d.euler.euler2mat(0, -np.pi / 3, 0, axes='rzxz'), dtype=torch.float, device=device)
    # 将位置和旋转信息合并，构成手部姿态
    hand_pose = torch.cat([torch.tensor([0, 0, 0], dtype=torch.float, device=device), rotation.T.ravel()[:6], joint_angles])
    # 将手部姿态传入手部模型
    hand_model.set_parameters(hand_pose.unsqueeze(0))

    # 获取手部的表面点、接触候选点和穿透关键点
    surface_points = hand_model.get_surface_points()[0].detach().cpu().numpy()
    contact_candidates = hand_model.get_contact_candidates()[0].detach().cpu().numpy()
    penetration_keypoints = hand_model.get_penetraion_keypoints()[0].detach().cpu().numpy()
    
    # 打印表面点和接触候选点的数量
    print('n_surface_points', surface_points.shape[0])
    print('n_contact_candidates', contact_candidates.shape[0])

    # 可视化
    # 获取手部模型的Plotly数据
    hand_plotly = hand_model.get_plotly_data(i=0, opacity=0.5, color='lightblue', with_contact_points=False)

    # 使用Plotly绘制表面点
    surface_points_plotly = [go.Scatter3d(x=surface_points[:, 0], y=surface_points[:, 1], z=surface_points[:, 2], mode='markers', marker=dict(color='lightblue', size=2))]

    # 使用Plotly绘制接触候选点
    contact_candidates_plotly = [go.Scatter3d(x=contact_candidates[:, 0], y=contact_candidates[:, 1], z=contact_candidates[:, 2], mode='markers', marker=dict(color='black', size=2))]

    # 使用Plotly绘制穿透关键点
    penetration_keypoints_plotly = [go.Scatter3d(x=penetration_keypoints[:, 0], y=penetration_keypoints[:, 1], z=penetration_keypoints[:, 2], mode='markers', marker=dict(color='red', size=3))]
    for penetration_keypoint in penetration_keypoints:
        # 为每个穿透关键点创建一个胶囊形状
        mesh = tm.primitives.Capsule(radius=0.01, height=0)
        v = mesh.vertices + penetration_keypoint  # 将穿透关键点位置添加到胶囊的顶点
        f = mesh.faces  # 获取网格的面
        # 创建Mesh3d对象并添加到穿透关键点的可视化列表中
        penetration_keypoints_plotly += [go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], color='burlywood', opacity=0.5)]

    # 创建Plotly的3D图形对象
    fig = go.Figure(hand_plotly + surface_points_plotly + contact_candidates_plotly + penetration_keypoints_plotly)

    # 设置图形的布局，确保数据在所有轴上的比例一致
    fig.update_layout(scene_aspectmode='data')

    # 显示图形
    fig.show()
