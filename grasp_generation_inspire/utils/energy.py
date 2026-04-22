"""
Last modified date: 2023.02.23
Author: Jialiang Zhang
Description: energy functions for robotic grasp optimization
"""

import torch


def cal_energy(hand_model, object_model, w_dis=100.0, w_pen=100.0, w_spen=10.0, w_joints=1.0, verbose=False):
    """
    计算机械手抓握物体的总能量函数，用于优化抓握姿态
    
    参数:
        hand_model: 手部模型，包含接触点、关节角度等信息
        object_model: 物体模型，包含几何形状和表面点
        w_dis: 接触距离能量权重 (默认: 100.0)
        w_pen: 穿透惩罚能量权重 (默认: 100.0)
        w_spen: 自穿透能量权重 (默认: 10.0)
        w_joints: 关节极限能量权重 (默认: 1.0)
        verbose: 是否返回各项能量的详细分解 (默认: False)
    
    返回:
        total_energy: 总能量值 (越小表示抓握越好)
        如果 verbose=True，额外返回各项能量分量
    """
    
    # --------------------------- E_dis: 接触距离能量 ---------------------------
    # 计算手部接触点与物体表面的距离，鼓励接触点尽可能接近物体表面
    batch_size, n_contact, _ = hand_model.contact_points.shape  # 获取批次大小和接触点数量
    device = object_model.device  # 获取计算设备 (CPU/GPU)
    
    # 计算接触点到物体表面的有向距离和法向量
    distance, contact_normal = object_model.cal_distance(hand_model.contact_points)
    # 对所有接触点的绝对距离求和，得到接触距离能量
    E_dis = torch.sum(distance.abs(), dim=-1, dtype=torch.float).to(device)

    # --------------------------- E_fc: 力闭合力能量 ---------------------------
    # 评估抓握的力闭合特性，确保接触力能平衡外部力矩
    contact_normal = contact_normal.reshape(batch_size, 1, 3 * n_contact)  # 重塑法向量维度
    
    # 构建变换矩阵，用于计算力螺旋的叉积项
    transformation_matrix = torch.tensor([[0, 0, 0, 0, 0, -1, 0, 1, 0],
                                          [0, 0, 1, 0, 0, 0, -1, 0, 0],
                                          [0, -1, 0, 1, 0, 0, 0, 0, 0]],
                                         dtype=torch.float, device=device)
    
    # 构建G矩阵（抓取矩阵），包含线性约束和旋转约束
    # 第一部分是单位矩阵，表示力的线性分量
    # 第二部分是位置与法向量的叉积，表示力矩分量
    g = torch.cat([torch.eye(3, dtype=torch.float, device=device).expand(batch_size, n_contact, 3, 3).reshape(batch_size, 3 * n_contact, 3),
                   (hand_model.contact_points @ transformation_matrix).view(batch_size, 3 * n_contact, 3)], 
                  dim=2).float().to(device)
    
    # 计算抓取矩阵的最小奇异值，评估力闭合能力
    # norm越小表示抓握越不稳定
    norm = torch.norm(contact_normal @ g, dim=[1, 2])
    E_fc = norm * norm  # 平方后作为能量项

    # --------------------------- E_joints: 关节极限能量 ---------------------------
    # 惩罚违反关节角度限制的配置，确保手部姿态在物理可行范围内
    # 计算超过上限的关节角度惩罚
    upper_violation = (hand_model.hand_pose[:, 9:] > hand_model.joints_upper) * (hand_model.hand_pose[:, 9:] - hand_model.joints_upper)
    # 计算低于下限的关节角度惩罚
    lower_violation = (hand_model.hand_pose[:, 9:] < hand_model.joints_lower) * (hand_model.joints_lower - hand_model.hand_pose[:, 9:])
    # 总关节极限能量为上下限违反的总和
    E_joints = torch.sum(upper_violation, dim=-1) + torch.sum(lower_violation, dim=-1)

    # --------------------------- E_pen: 穿透能量 ---------------------------
    # 惩罚手部与物体之间的几何穿透，确保无碰撞抓握
    # 获取物体的缩放因子并调整表面点
    object_scale = object_model.object_scale_tensor.flatten().unsqueeze(1).unsqueeze(2)
    object_surface_points = object_model.surface_points_tensor * object_scale  # (n_objects * batch_size_each, num_samples, 3)
    
    # 计算手部到物体表面点的距离
    distances = hand_model.cal_distance(object_surface_points)

    # ======== 添加调试打印 (Debug) ========
    # 打印距离的统计信息，帮助我们判断符号方向
    # if verbose or True: # 强制打印
    #     print(f"\n[DEBUG SDF] Distances -> Min: {distances.min().item():.6f}, Max: {distances.max().item():.6f}, Mean: {distances.mean().item():.6f}")
    #     # 如果有穿透（假设负数是穿透），打印负数的最大绝对值
    #     if (distances < 0).any():
    #         print(f"[DEBUG SDF] Found Negative Values (Potential Penetration)! Min Neg: {distances[distances<0].min().item():.6f}")
    #     else:
    #         print(f"[DEBUG SDF] No Negative Values found. (All positive)")
    # ====================================


    distances[distances <= 0] = 0  # 只考虑穿透情况（距离为负），非穿透距离设为0
    E_pen = distances.sum(-1)  # 对所有表面点的穿透量求和
    

    # --------------------------- E_spen: 自穿透能量 ---------------------------
    # 惩罚手部自身部件之间的穿透（如手指间相互穿透）
    E_spen = hand_model.self_penetration()

    # --------------------------- 总能量计算与返回 ---------------------------
    # 加权求和各项能量分量
    total_energy = E_fc + w_dis * E_dis + w_pen * E_pen + w_spen * E_spen + w_joints * E_joints
    
    if verbose:
        # 返回总能量和各项分量，用于调试和分析
        return total_energy, E_fc, E_dis, E_pen, E_spen, E_joints
    else:
        # 只返回总能量，用于优化过程
        return total_energy