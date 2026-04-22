"""
Last modified date: 2023.02.23
Author: Jialiang Zhang, Ruicheng Wang
Description: 机器人手抓取姿势初始化模块
             通过在物体膨胀凸包上采样生成多样化的初始抓取姿态
"""

import torch
import transforms3d
import math
import pytorch3d.structures
import pytorch3d.ops
import trimesh as tm
import numpy as np
import torch.nn.functional


def initialize_convex_hull(hand_model, object_model, args):
    """
    基于物体凸包的抓取姿态初始化函数
    
    核心思想：在膨胀的凸包表面采样点，生成手到物体的候选接近方向和位置，然后
    通过随机参数生成多样化的初始抓取姿态。
    
    Parameters
    ----------
    hand_model: hand_model.HandModel
        手部模型实例
    object_model: object_model.ObjectModel
        物体模型实例
    args: Namespace
        配置参数，包含距离范围、角度范围、抖动强度等
    """

    device = hand_model.device
    n_objects = len(object_model.object_mesh_list)  # 物体数量
    batch_size_each = object_model.batch_size_each  # 每个物体的批量大小
    total_batch_size = n_objects * batch_size_each  # 总批量大小

    # 初始化平移和旋转张量
    translation = torch.zeros([total_batch_size, 3], dtype=torch.float, device=device)
    rotation = torch.zeros([total_batch_size, 3, 3], dtype=torch.float, device=device)

    # 为每个物体生成初始抓取姿态
    for i in range(n_objects):
        
        # --- 生成膨胀凸包 ---
        # 获取原始凸包并应用最大缩放因子，确保覆盖整个物体
        mesh_origin = object_model.object_mesh_list[i].convex_hull
        vertices = mesh_origin.vertices.copy()
        faces = mesh_origin.faces
        vertices *= object_model.object_scale_tensor[i].max().item()
        mesh_origin = tm.Trimesh(vertices, faces)
        
        # 移除退化面片，提高网格质量
        mesh_origin.faces = mesh_origin.faces[mesh_origin.remove_degenerate_faces()]
        
        # 沿法向膨胀顶点，创建更大的抓取空间（避免碰撞）
        vertices += 0.2 * vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
        mesh = tm.Trimesh(vertices=vertices, faces=faces).convex_hull
        
        # 转换为PyTorch3D格式用于采样
        vertices = torch.tensor(mesh.vertices, dtype=torch.float, device=device)
        faces = torch.tensor(mesh.faces, dtype=torch.float, device=device)
        mesh_pytorch3d = pytorch3d.structures.Meshes(vertices.unsqueeze(0), faces.unsqueeze(0))

        # --- 在膨胀凸包表面采样点 ---
        # 密集采样点云（100倍批量大小）
        dense_point_cloud = pytorch3d.ops.sample_points_from_meshes(mesh_pytorch3d, num_samples=100 * batch_size_each)
        
        # 使用最远点采样(FPS)获取均匀分布的表面点作为抓取位置候选
        p = pytorch3d.ops.sample_farthest_points(dense_point_cloud, K=batch_size_each)[0][0]
        
        # 计算每个采样点到原始凸包的最近点（用于确定法向量）
        closest_points, _, _ = mesh_origin.nearest.on_surface(p.detach().cpu().numpy())
        closest_points = torch.tensor(closest_points, dtype=torch.float, device=device)
        
        # 计算从采样点到最近点的方向向量并归一化（抓取接近方向）
        n = (closest_points - p) / (closest_points - p).norm(dim=1).unsqueeze(1)

        # --- 采样随机参数 ---
        # 采样手到物体的距离（沿抓取方向）
        distance = args.distance_lower + (args.distance_upper - args.distance_lower) * torch.rand([batch_size_each], dtype=torch.float, device=device)
        
        
        # --------添加调试信息-------
        print(f"【初始化调试】distance_lower={args.distance_lower}, distance_upper={args.distance_upper}")
        print(f"【初始化调试】生成的distance范围: {distance.min().item():.3f} ~ {distance.max().item():.3f}米")
        # --------添加调试信息-------


        # 采样手相对于抓取方向的偏离角度（球面扇形）
        deviate_theta = args.theta_lower + (args.theta_upper - args.theta_lower) * torch.rand([batch_size_each], dtype=torch.float, device=device)
        
        # 采样其他旋转自由度（增加姿态多样性）
        process_theta = 2 * math.pi * torch.rand([batch_size_each], dtype=torch.float, device=device)
        rotate_theta = 2 * math.pi * torch.rand([batch_size_each], dtype=torch.float, device=device)

        # --- 求解变换矩阵 ---
        # rotation_hand: 将手的抓取方向对齐到+Z轴的基础旋转
        # rotation_local: 在局部坐标系中随机扰动手姿态（锥形分布）
        # rotation_global和translation: 将手变换到从凸包采样的位置p

        rotation_local = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)
        rotation_global = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)
        
        for j in range(batch_size_each):
            # 局部旋转：绕Z-X-Z轴的欧拉角（增加姿态多样性）
            rotation_local[j] = torch.tensor(
                transforms3d.euler.euler2mat(process_theta[j], deviate_theta[j], rotate_theta[j], axes='rzxz'), 
                dtype=torch.float, device=device
            )
            
            # 全局旋转：将手的+Z轴对齐到抓取方向n（从表面点指向物体）
            # 计算偏航角：atan2(ny, nx) - pi/2
            # 计算俯仰角：-acos(nz)
            rotation_global[j] = torch.tensor(
                transforms3d.euler.euler2mat(math.atan2(n[j, 1], n[j, 0]) - math.pi / 2, -math.acos(n[j, 2]), 0, axes='rzxz'), 
                dtype=torch.float, device=device
            )
        
        # 计算平移：p - distance * (旋转后的+Z方向)
        translation[i * batch_size_each: (i + 1) * batch_size_each] = p - distance.unsqueeze(1) * (
            rotation_global @ rotation_local @ torch.tensor([0, 0, 1], dtype=torch.float, device=device).reshape(1, -1, 1)
        ).squeeze(2)


        # --------添加调试信息-------计算实际距离并打印
        actual_distance = torch.norm(p - translation[i*batch_size_each:(i+1)*batch_size_each], dim=1)
        print(f"【初始化调试】实际手到采样点距离: {actual_distance.min().item():.3f} ~ {actual_distance.max().item():.3f}米")
        # --------添加调试信息-------

        
        # 基础手旋转：预旋转手模型使其抓取方向指向+Z
        rotation_hand = torch.tensor(transforms3d.euler.euler2mat(0, -np.pi / 3, 0, axes='rzxz'), dtype=torch.float, device=device)
       

        # 组合最终旋转矩阵
        rotation[i * batch_size_each: (i + 1) * batch_size_each] = rotation_global @ rotation_local @ rotation_hand
    
    # --- 初始化关节角度 ---
    # joint_angles_mu: 手工设计的规范手姿（近似的自然抓取姿态）
    # 使用截断正态分布对规范姿态进行抖动，生成多样化的手指弯曲
    
    joint_angles_mu = torch.tensor([
        1.0,0,0.2,0.1,  
        0.2,0.4,  
        0.15,0.3, 
        0.1,0.2, 
        0.05,0.1
    ], dtype=torch.float, device=device)  # 12个关节角度
    
    # 根据关节限位计算标准差
    joint_angles_sigma = args.jitter_strength * (hand_model.joints_upper - hand_model.joints_lower)
  
    # joint_angles = torch.zeros([total_batch_size, hand_model.n_dofs], dtype=torch.float, device=device)
    
    # # 为每个关节独立采样截断正态分布
    # for i in range(hand_model.n_dofs):
    #     torch.nn.init.trunc_normal_(
    #         joint_angles[:, i], 
    #         joint_angles_mu[i], 
    #         joint_angles_sigma[i], 
    #         hand_model.joints_lower[i] - 1e-6, 
    #         hand_model.joints_upper[i] + 1e-6
    #     )

    # ========================== 修改开始 ==========================
    # 【核心修改】将初始化移至 CPU 进行，避开 NVRTC 编译错误
    # 这一步计算量极小，CPU 毫秒级即可完成，不会影响整体速度
    
    # 1. 在 CPU 上创建张量
    joint_angles = torch.zeros([total_batch_size, hand_model.n_dofs], dtype=torch.float, device='cpu')
    
    # 2. 准备 CPU 端的数据 (避免 device 不匹配报错)
    joint_angles_mu_cpu = joint_angles_mu.cpu()
    joint_angles_sigma_cpu = joint_angles_sigma.cpu()
    joints_lower_cpu = hand_model.joints_lower.cpu()
    joints_upper_cpu = hand_model.joints_upper.cpu()
    
    # 3. 执行截断正态分布采样 (在 CPU 上非常稳定)
    for i in range(hand_model.n_dofs):
        torch.nn.init.trunc_normal_(
            joint_angles[:, i], 
            joint_angles_mu_cpu[i], 
            joint_angles_sigma_cpu[i], 
            joints_lower_cpu[i] - 1e-6, 
            joints_upper_cpu[i] + 1e-6
        )
    
    # 4. 初始化完成后，立刻把数据送回 GPU，供后续优化使用
    joint_angles = joint_angles.to(device)
    # ========================== 修改结束 ==========================

    # 组合手姿态参数：平移 + 旋转（前2行） + 关节角度
    hand_pose = torch.cat([
        translation,
        rotation.transpose(1, 2)[:, :2].reshape(-1, 6),  # 旋转矩阵转置后取前两行展平
        joint_angles
    ], dim=1)
    hand_pose.requires_grad_()  # 设置需要梯度计算

    # --- 初始化接触点索引 ---
    # 从候选接触点中随机采样，用于后续接触优化
    contact_point_indices = torch.randint(hand_model.n_contact_candidates, size=[total_batch_size, args.n_contact], device=device)

    # 将参数设置到手模型中
    hand_model.set_parameters(hand_pose, contact_point_indices)