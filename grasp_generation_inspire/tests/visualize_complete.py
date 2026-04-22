#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inspire手模型对比可视化（Plotly版）- 关节优先版
策略：先计算关节变换，再在局部坐标系中放置Capsule
"""

import os
import sys
os.chdir(os.path.dirname(os.path.dirname(__file__)))
sys.path.append(os.path.realpath('.'))

import numpy as np
import torch
import trimesh as tm
import transforms3d
import plotly.graph_objects as go
from scipy.spatial.transform import Rotation
from grasp_generation_inspire.utils.hand_model_capsule import HandModel

# ==================== 拟合参数（只需位置和尺寸，不要rotation） ====================
# 关键：这里的center是相对于link局部坐标系的，不是世界坐标系！
FITTING_PARAMS = {
    # 手掌box参数
    'R_hand_base_link': {
        'type': 'box',
        'size': (0.085579, 0.057540, 0.148628),
        'center': [-0.076166, -0.248686, -0.012283],
        'rotation': np.eye(3)
    },
    # 手指capsule参数
    'R_thumb_proximal_base': {
        'type': 'capsule',
        'radius': 0.012100,
        'half_height': 0.012519,
        'center': [-0.001950, -0.010015, 0.001313],
        'rotation': Rotation.from_quat([0.292115, 0.728472, 0.0, 0.619675]).as_matrix()
    },
    'R_thumb_proximal': {
        'type': 'capsule',
        'radius': 0.020304,
        'half_height': 0.034236,
        'center': [0.0006407322362065315, 0.024027949199080467, -0.0003472705720923841],
        'rotation': Rotation.from_quat([-0.6484089169386144, -0.006381076338185332, 0.0, 0.7612654979041539]).as_matrix()
    },
    'R_thumb_intermediate': {
        'type': 'capsule',
        'radius': 0.016070,
        'half_height': 0.020717,
        'center': [-4.029189312859671e-06, 0.0028529874980449677, -0.00721397390589118],
        'rotation': Rotation.from_quat([0.5718641380662893, -0.0002672051535246049, 0.0, 0.8203483017567025]).as_matrix()
    },
    'R_thumb_distal': {
        'type': 'capsule',
        'radius': 0.009418,
        'half_height': 0.015108,
        'center': [3.7816964322701097e-05, 0.01230395957827568, -0.00033679252373985946],
        'rotation': Rotation.from_quat([0.6402217342490621, 0.00015978325692126482, 0.0, 0.7681901492888555]).as_matrix()
    },
    'R_index_proximal': {
        'type': 'capsule',
        'radius': 0.015369,
        'half_height': 0.022734,
        'center': [0.009864111430943012, 0.01578507199883461, 0.001300989999435842],
        'rotation': Rotation.from_quat([0.5552047589412076, 0.0003514391119271195, 0.0, 0.8317136238751811]).as_matrix()
    },
    'R_index_distal': {
        'type': 'capsule',
        'radius': 0.008872,
        'half_height': 0.026721,
        'center': [0.008319281972944736, 0.01718709245324135, 0.001987570896744728],
        'rotation': Rotation.from_quat([0.5547530587890905, 0.0004392357632995397, 0.0, 0.8320149342626563]).as_matrix()
    },
    'R_middle_proximal': {
        'type': 'capsule',
        'radius': 0.015369,
        'half_height': 0.022734,
        'center': [0.008028306066989899, 0.01578507199883461, 0.001300989999435842],
        'rotation': Rotation.from_quat([0.5552047589402214, 0.00035143450443071776, 0.0, 0.8317136238777862]).as_matrix()
    },
    'R_middle_distal': {
        'type': 'capsule',
        'radius': 0.009897,
        'half_height': 0.028379,
        'center': [0.006398341618478298, 0.02302490919828415, 0.0035935628693550825],
        'rotation': Rotation.from_quat([0.5894817032832403, -0.00018881144925879783, 0.0, 0.8077817068023553]).as_matrix()
    },
    'R_ring_proximal': {
        'type': 'capsule',
        'radius': 0.015369,
        'half_height': 0.022734,
        'center': [0.007984118536114693, 0.01578507199883461, 0.001300989999435842],
        'rotation': Rotation.from_quat([0.5552047589387349, 0.0003514275593074654, 0.0, 0.8317136238817131]).as_matrix()
    },
    'R_ring_distal': {
        'type': 'capsule',
        'radius': 0.008820,
        'half_height': 0.026721,
        'center': [0.008012518286705017, 0.017126290127635002, 0.0019512645667418838],
        'rotation': Rotation.from_quat([0.7933110131640484, 0.0006380285413074998, 0.0, -0.6088162525033408]).as_matrix()
    },
    'R_pinky_proximal': {
        'type': 'capsule',
        'radius': 0.015369,
        'half_height': 0.022734,
        'center': [0.00785202719271183, 0.01578507199883461, 0.001300989999435842],
        'rotation': Rotation.from_quat([0.5552047589412874, 0.0003514394845922696, 0.0, 0.8317136238749703]).as_matrix()
    },
    'R_pinky_distal': {
        'type': 'capsule',
        'radius': 0.009272,
        'half_height': 0.022729,
        'center': [0.007898397743701935, 0.012840831652283669, 0.0018461733125150204],
        'rotation': Rotation.from_quat([0.8016586769767919, -0.00047781243258392407, 0.0, -0.5977818476025337]).as_matrix()
    },
}

# ==================== 核心函数：先关节，再套胶囊 ====================
def get_fitted_hand_plotly_data(hand_model, i=0, opacity=0.5, color='lightcoral', pose=None):
    """
    新策略：先计算世界变换，再在局部坐标系中放置primitive
    """
    if pose is not None:
        pose = np.array(pose, dtype=np.float32)
    
    data = []
    side_offset = np.array([0.15, 0, 0])  # 右侧平移15cm
    
    for link_name, params in FITTING_PARAMS.items():
        # 1. 创建primitive几何体（在标准姿态下）
        if params['type'] == 'box':
            # Box就在原点，不需要额外平移
            vertices = tm.primitives.Box(extents=params['size']).vertices
            faces = tm.primitives.Box(extents=params['size']).faces
        else:
            capsule = tm.primitives.Capsule(radius=params['radius'], height=params['half_height']*2)
            # Capsule默认Z轴对齐，直接取其顶点
            vertices = capsule.vertices
            faces = capsule.faces
        
        # 2. 应用局部center偏移（在局部坐标系中移动primitive）
        if 'center' in params:
            vertices = vertices + np.array(params['center'], dtype=np.float32)
        
        # 3. 获取该link的世界变换矩阵（左手到世界坐标系）
        if link_name in hand_model.current_status:
            world_transform = hand_model.current_status[link_name].get_matrix().cpu().numpy()[0]
            
            # 手动应用变换：v' = R @ v + t
            R = world_transform[:3, :3]
            t = world_transform[:3, 3]
            vertices = vertices @ R.T + t  # 顶点变换到世界坐标系
            
            print(f"✅ {link_name} 关节变换成功")
        
        # 4. 应用全局变换（手整体旋转平移）
        global_rotation = hand_model.global_rotation[i].cpu().numpy()
        global_translation = hand_model.global_translation[i].cpu().numpy()
        
        if global_translation.ndim > 1:
            global_translation = global_translation.flatten()
        
        vertices = vertices @ global_rotation.T + global_translation
        
        # 5. 并排显示平移
        vertices = vertices + side_offset
        
        # 6. plotly数据
        data.append(go.Mesh3d(
            x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color=color, opacity=opacity,
            name=f'fitted_{link_name}'
        ))
    
    return data

# ==================== 主函数 ====================
if __name__ == '__main__':
    device = torch.device('cpu')

    hand_model = HandModel(
        mjcf_path='inspire3rmj/inspire_hand_r_obj.xml',
        mesh_path='inspire3rmj/meshes_obj',
        contact_points_path='inspire3rmj/contact_points.json',
        penetration_points_path='inspire3rmj/penetration_points.json',
        n_surface_points=2000,
        device=device
    )

    print(f"自由度数量: {hand_model.n_dofs}")

    # 关节角度（伸直）
    joint_angles = torch.tensor([
        0, 0, 0, 0,  # 拇指
        0, 0,        # 食指
        0, 0,        # 中指
        0, 0,        # 无名指
        0, 0         # 小指
    ], dtype=torch.float, device=device)

    # 手部姿态
    rotation = torch.tensor(transforms3d.euler.euler2mat(0, -np.pi / 3, 0, axes='rzxz'), dtype=torch.float, device=device)
    hand_pose = torch.cat([
        torch.tensor([0, 0, 0], dtype=torch.float, device=device),
        rotation.T.ravel()[:6],
        joint_angles
    ])

    hand_model.set_parameters(hand_pose.unsqueeze(0))

    # 可视化
    original_hand_plotly = hand_model.get_plotly_data(
        i=0, opacity=0.5, color='lightblue', with_contact_points=False
    )

    fitted_hand_plotly = get_fitted_hand_plotly_data(
        hand_model=hand_model,
        i=0, opacity=0.5, color='lightcoral'
    )

    fig = go.Figure(original_hand_plotly + fitted_hand_plotly)

    fig.update_layout(
        title="Inspire手模型对比：关节优先装配",
        scene=dict(
            aspectmode='data',
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
        )
    )

    print("\n" + "="*50)
    print("🎉 正在显示3D对比图...")
    print("="*50 + "\n")
    fig.show()