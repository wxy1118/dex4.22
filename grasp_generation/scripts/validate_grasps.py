"""
Last modified date: 2023.02.23
Author: Ruicheng Wang
Description: validate grasps on Isaac simulator
"""

# 导入必要的库
import os
import sys

# 将当前目录添加到系统路径中
sys.path.append(os.path.realpath('.'))

# 导入自定义模块和第三方库
from utils.isaac_validator import IsaacValidator  # Isaac仿真验证器
import argparse
import torch
import numpy as np
import transforms3d  # 用于转换和旋转操作
from utils.hand_model import HandModel  # 手部模型
from utils.object_model import ObjectModel  # 物体模型

# 主函数
if __name__ == '__main__':
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser()
    # 解析各种命令行参数
    parser.add_argument('--gpu', default=3, type=int)  # 使用的GPU编号
    parser.add_argument('--val_batch', default=500, type=int)  # 验证批次大小
    parser.add_argument('--mesh_path', default="../data/meshdata", type=str)  # 物体网格路径
    parser.add_argument('--grasp_path', default="../data/graspdata", type=str)  # 抓取数据路径
    parser.add_argument('--result_path', default="../data/dataset", type=str)  # 结果保存路径
    parser.add_argument('--object_code', default="sem-Xbox360-d0dff348985d4f8e65ca1b579a4b8d2", type=str)  # 物体的代码（标识符）
    parser.add_argument('--index', type=int)  # 如果提供索引，则进入调试模式
    parser.add_argument('--no_force', action='store_true')  # 是否不使用力学模型
    parser.add_argument('--thres_cont', default=0.001, type=float)  # 连续性阈值
    parser.add_argument('--dis_move', default=0.001, type=float)  # 移动距离阈值
    parser.add_argument('--grad_move', default=500, type=float)  # 梯度移动步长
    parser.add_argument('--penetration_threshold', default=0.001, type=float)  # 穿透阈值

    # 解析命令行参数
    args = parser.parse_args()

    # 定义关节、旋转和位移的名称
    translation_names = ['WRJTx', 'WRJTy', 'WRJTz']
    rot_names = ['WRJRx', 'WRJRy', 'WRJRz']
    joint_names = [
        'robot0:FFJ3', 'robot0:FFJ2', 'robot0:FFJ1', 'robot0:FFJ0',
        'robot0:MFJ3', 'robot0:MFJ2', 'robot0:MFJ1', 'robot0:MFJ0',
        'robot0:RFJ3', 'robot0:RFJ2', 'robot0:RFJ1', 'robot0:RFJ0',
        'robot0:LFJ4', 'robot0:LFJ3', 'robot0:LFJ2', 'robot0:LFJ1', 'robot0:LFJ0',
        'robot0:THJ4', 'robot0:THJ3', 'robot0:THJ2', 'robot0:THJ1', 'robot0:THJ0'
    ]

    # 清除CUDA设备配置
    os.environ.pop("CUDA_VISIBLE_DEVICES")
    # 创建结果保存路径
    os.makedirs(args.result_path, exist_ok=True)

    # 如果不使用强制执行（即不进行物理力学优化）
    if not args.no_force:
        # 设置使用的设备（GPU或CPU）
        device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
        # 加载抓取数据
        data_dict = np.load(os.path.join(args.grasp_path, args.object_code + '.npy'), allow_pickle=True)
        batch_size = data_dict.shape[0]

        # 初始化手部状态和缩放张量
        hand_state = []
        scale_tensor = []
        for i in range(batch_size):
            qpos = data_dict[i]['qpos']
            scale = data_dict[i]['scale']
            # 计算物体旋转矩阵
            rot = np.array(transforms3d.euler.euler2mat(*[qpos[name] for name in rot_names]))
            rot = rot[:, :2].T.ravel().tolist()
            # 创建手部状态张量
            hand_pose = torch.tensor([qpos[name] for name in translation_names] + rot + [
                qpos[name] for name in joint_names], dtype=torch.float, device=device)
            hand_state.append(hand_pose)
            scale_tensor.append(scale)

        # 将手部状态堆叠成一个张量，并设置为需要梯度
        hand_state = torch.stack(hand_state).to(device).requires_grad_()
        scale_tensor = torch.tensor(scale_tensor).reshape(1, -1).to(device)

        # 初始化手部模型
        hand_model = HandModel(
            mjcf_path='mjcf/shadow_hand_wrist_free.xml',
            mesh_path='mjcf/meshes',
            contact_points_path='mjcf/contact_points.json',
            penetration_points_path='mjcf/penetration_points.json',
            n_surface_points=2000,
            device=device
        )
        hand_model.set_parameters(hand_state)

        # 初始化物体模型
        object_model = ObjectModel(
            data_root_path=args.mesh_path,
            batch_size_each=batch_size,
            num_samples=0,
            device=device
        )
        object_model.initialize(args.object_code)
        object_model.object_scale_tensor = scale_tensor

        # 计算手部接触点和法向量
        contact_points_hand = torch.zeros((batch_size, 19, 3)).to(device)
        contact_normals = torch.zeros((batch_size, 19, 3)).to(device)

        for i, link_name in enumerate(hand_model.mesh):
            if len(hand_model.mesh[link_name]['surface_points']) == 0:
                continue
            # 获取当前手部模型的表面点
            surface_points = hand_model.current_status[link_name].transform_points(
                hand_model.mesh[link_name]['surface_points']).expand(batch_size, -1, 3)
            surface_points = surface_points @ hand_model.global_rotation.transpose(1, 2) + hand_model.global_translation.unsqueeze(1)
            # 计算距离和法向量
            distances, normals = object_model.cal_distance(surface_points)
            nearest_point_index = distances.argmax(dim=1)
            nearest_distances = torch.gather(distances, 1, nearest_point_index.unsqueeze(1))
            nearest_points_hand = torch.gather(surface_points, 1, nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3))
            nearest_normals = torch.gather(normals, 1, nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3))
            # 判断是否满足接触阈值
            admited = -nearest_distances < args.thres_cont
            admited = admited.reshape(-1, 1, 1).expand(-1, 1, 3)
            # 更新接触点和法向量
            contact_points_hand[:, i:i+1, :] = torch.where(admited, nearest_points_hand, contact_points_hand[:, i:i+1, :])
            contact_normals[:, i:i+1, :] = torch.where(admited, nearest_normals, contact_normals[:, i:i+1, :])

        # 设置目标接触点位置并计算损失
        target_points = contact_points_hand + contact_normals * args.dis_move
        loss = (target_points.detach().clone() - contact_points_hand).square().sum()
        loss.backward()

        # 更新手部状态
        with torch.no_grad():
            hand_state[:, 9:] += hand_state.grad[:, 9:] * args.grad_move
            hand_state.grad.zero_()

    # 初始化Isaac仿真器
    # sim = IsaacValidator(gpu=args.gpu)
    # 如果提供了索引，则进入GUI调试模式
    # if (args.index is not None):
    #     sim = IsaacValidator(gpu=args.gpu, mode="gui")

    # ================= 修改点 =================
    if (args.index is not None):
        sim = IsaacValidator(gpu=args.gpu, mode="gui")
    else:
        sim = IsaacValidator(gpu=args.gpu)
    # ================= 修改点 =================

    # 重新加载抓取数据
    data_dict = np.load(os.path.join(args.grasp_path, args.object_code + '.npy'), allow_pickle=True)
    batch_size = data_dict.shape[0]
    scale_array = []
    hand_poses = []
    rotations = []
    translations = []
    E_pen_array = []

    # 处理抓取数据
    for i in range(batch_size):
        qpos = data_dict[i]['qpos']
        scale = data_dict[i]['scale']
        rot = [qpos[name] for name in rot_names]
        rot = transforms3d.euler.euler2quat(*rot)
        rotations.append(rot)
        translations.append(np.array([qpos[name] for name in translation_names]))
        hand_poses.append(np.array([qpos[name] for name in joint_names]))
        scale_array.append(scale)
        E_pen_array.append(data_dict[i]["E_pen"])

    E_pen_array = np.array(E_pen_array)

    # 如果没有强制执行，则使用更新后的手部姿态
    if not args.no_force:
        hand_poses = hand_state[:, 9:]

    # 如果提供了索引，则使用GUI进行调试
    if (args.index is not None):
        sim.set_asset("open_ai_assets", "hand/shadow_hand.xml",
                       os.path.join(args.mesh_path, args.object_code, "coacd"), "coacd.urdf")
        index = args.index
        sim.add_env_single(rotations[index], translations[index], hand_poses[index],
                           scale_array[index], 0)
        result = sim.run_sim()
        print(result)
    else:
        # 对整个批次进行验证
        simulated = np.zeros(batch_size, dtype=np.bool8)
        offset = 0
        result = []
        for batch in range(batch_size // args.val_batch):
            offset_ = min(offset + args.val_batch, batch_size)
            sim.set_asset("open_ai_assets", "hand/shadow_hand.xml",
                           os.path.join(args.mesh_path, args.object_code, "coacd"), "coacd.urdf")
            # 添加每个物体到仿真环境中
            for index in range(offset, offset_):
                sim.add_env(rotations[index], translations[index], hand_poses[index],
                            scale_array[index])
            result = [*result, *sim.run_sim()]
            sim.reset_simulator()
            offset = offset_
        
        # 获取仿真结果并进行验证
        for i in range(batch_size):
            simulated[i] = np.array(sum(result[i * 6:(i + 1) * 6]) == 6)

        # 判断是否符合穿透阈值
        estimated = E_pen_array < args.penetration_threshold
        valid = simulated * estimated
        print(
            f'estimated: {estimated.sum().item()}/{batch_size}, '
            f'simulated: {simulated.sum().item()}/{batch_size}, '
            f'valid: {valid.sum().item()}/{batch_size}')
        
        # ================= [新增功能：写入日志 txt] =================
        valid_indices = np.where(valid)[0]
        if len(valid_indices) > 0:
            print(f"🎉 发现有效抓取索引: {valid_indices}")

        # 日志文件将保存在结果文件夹下，例如: ../data/dataset_validated/validation_summary.txt
        log_file_path = os.path.join(args.result_path, "validation_summary.txt")
        
        # 使用 "a" (append) 模式打开文件，这样多个物体会追加到同一个文件里
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(f"物体 (Object): {args.object_code}\n")
            f.write(f"  估计有效 (Estimated): {estimated.sum().item()}/{batch_size}\n")
            f.write(f"  仿真成功 (Simulated): {simulated.sum().item()}/{batch_size}\n")
            f.write(f"  最终有效 (Valid):     {valid.sum().item()}/{batch_size}\n")
            
            if len(valid_indices) > 0:
                # 使用 .tolist() 可以完整打印所有数字，避免 Numpy 数组中间出现省略号
                f.write(f"  有效索引 (Indices):   {valid_indices.tolist()}\n")
            else:
                f.write(f"  有效索引 (Indices):   无\n")
            f.write("-" * 60 + "\n")
        # ============================================================
        
        
        # 保存有效的抓取动作
        result_list = []
        for i in range(batch_size):
            if (valid[i]):
                new_data_dict = {}
                new_data_dict["qpos"] = data_dict[i]["qpos"]
                new_data_dict["scale"] = data_dict[i]["scale"]
                result_list.append(new_data_dict)

        # 保存结果
        np.save(os.path.join(args.result_path, args.object_code + '.npy'), result_list, allow_pickle=True)

    # 销毁仿真器实例
    sim.destroy()
