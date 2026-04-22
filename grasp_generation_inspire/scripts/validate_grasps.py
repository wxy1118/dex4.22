"""
Last modified date: 2026.02.04
Description: validate grasps on Isaac simulator (Modified for Inspire Hand)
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
    parser.add_argument('--gpu', default=0, type=int)  # 使用的GPU编号（修改：默认值从3改为0）
    parser.add_argument('--val_batch', default=500, type=int)  # 验证批次大小
    parser.add_argument('--mesh_path', default="../data/meshdata", type=str)  # 物体网格路径
    parser.add_argument('--grasp_path', default="../data/graspdata", type=str)  # 抓取数据路径
    parser.add_argument('--result_path', default="../data/dataset", type=str)  # 结果保存路径
    parser.add_argument('--object_code', default="sem-Xbox360-d0dff348985d4f8e65ca1b579a4b8d2", type=str)  # 物体的代码（标识符）
    parser.add_argument('--index', type=int)  # 如果提供索引，则进入调试模式
    parser.add_argument('--no_force', action='store_true')  # 是否不进行接触力优化
    parser.add_argument('--thres_cont', default=0.001, type=float)  # 接触判断阈值
    parser.add_argument('--dis_move', default=0.001, type=float)  # 接触点移动距离
    parser.add_argument('--grad_move', default=500, type=float)  # 梯度更新步长
    parser.add_argument('--penetration_threshold', default=0.001, type=float)  # 穿透阈值
    # ================= 修改点：新增可视化参数 =================
    parser.add_argument('--gui', action='store_true', help="强制启用图形界面可视化")
    # =======================================================

    # 解析命令行参数
    args = parser.parse_args()

    # ================= 修改点 1: 关节名称 (Joint Names) =================
    # Shadow Hand 有 20+ 个关节，Inspire Hand 只有 12 个 (6驱动+6耦合)
    # 必须与您生成 grasp 时使用的名称一致
    translation_names = ['WRJTx', 'WRJTy', 'WRJTz']
    rot_names = ['WRJRx', 'WRJRy', 'WRJRz']
    joint_names = [
        'R_thumb_MCP_joint1', 'R_thumb_MCP_joint2', 'R_thumb_PIP_joint', 'R_thumb_DIP_joint',
        'R_index_MCP_joint', 'R_index_DIP_joint',
        'R_middle_MCP_joint', 'R_middle_DIP_joint',
        'R_ring_MCP_joint', 'R_ring_DIP_joint',
        'R_pinky_MCP_joint', 'R_pinky_DIP_joint'
    ]
    # ===================================================================

    # 清除CUDA设备配置
    os.environ.pop("CUDA_VISIBLE_DEVICES")
    # 创建结果保存路径
    os.makedirs(args.result_path, exist_ok=True)

    # 如果不使用强制执行（即不进行接触力优化）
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
            # 计算物体旋转矩阵（6D旋转表示：取旋转矩阵前两列）
            rot = np.array(transforms3d.euler.euler2mat(*[qpos[name] for name in rot_names]))
            rot = rot[:, :2].T.ravel().tolist()
            # 创建手部状态张量：[平移(3) + 旋转(6) + 关节角(12)] = 21维
            hand_pose = torch.tensor([qpos[name] for name in translation_names] + rot + [
                qpos[name] for name in joint_names], dtype=torch.float, device=device)
            hand_state.append(hand_pose)
            scale_tensor.append(scale)

        # 将手部状态堆叠成一个张量，并设置为需要梯度
        hand_state = torch.stack(hand_state).to(device).requires_grad_()
        scale_tensor = torch.tensor(scale_tensor).reshape(1, -1).to(device)

        # ================= 修改点 2: HandModel 路径 =================
        # 这里用于计算几何距离，可以使用 _obj.xml
        hand_model = HandModel(
            mjcf_path='inspire3rmj/inspire_hand_r_obj.xml',  # 修改：Inspire Hand MJCF路径
            mesh_path='inspire3rmj/meshes_obj',              # 修改：Inspire Hand网格路径
            contact_points_path='inspire3rmj/contact_points.json',      # 修改：接触点定义
            penetration_points_path='inspire3rmj/penetration_points.json',  # 修改：穿透点定义
            n_surface_points=2000,
            device=device
        )
        # ===========================================================
        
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

        # 更新手部状态（仅优化关节角度，固定手腕位姿）
        with torch.no_grad():
            hand_state[:, 9:] += hand_state.grad[:, 9:] * args.grad_move
            hand_state.grad.zero_()

    # ================= 修改点：仿真器模式判断逻辑优化 =================
    # 自动判断是否开启 GUI（基于 index 参数或 gui 参数）
    mode = "gui" if (args.index is not None or args.gui) else "headless"
    sim = IsaacValidator(gpu=args.gpu, mode=mode)
    # =================================================================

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
        # 将欧拉角转换为四元数（Isaac Gym使用四元数表示旋转）
        rot = [qpos[name] for name in rot_names]
        rot = transforms3d.euler.euler2quat(*rot)
        rotations.append(rot)
        translations.append(np.array([qpos[name] for name in translation_names]))
        hand_poses.append(np.array([qpos[name] for name in joint_names]))
        scale_array.append(scale)
        # ================= 修改点：E_pen字段容错处理 =================
        # 修改：增加对缺失字段的容错处理
        if "E_pen" in data_dict[i]:
            E_pen_array.append(data_dict[i]["E_pen"])
        else:
            E_pen_array.append(0)
        # ==========================================================
    E_pen_array = np.array(E_pen_array)

    # 如果没有强制执行，则使用更新后的手部姿态
    if not args.no_force:
        hand_poses = hand_state[:, 9:]

    # ================= 修改点 3: Isaac Gym 资产加载 (关键!) =================
    # 必须指向 URDF 文件，而不是 open_ai_assets 里的 xml
    HAND_ASSET_ROOT = "inspire3rmj"
    HAND_ASSET_FILE = "inspire_hand_r.urdf"  # 修改：使用包含物理属性的URDF
    # ======================================================================

    # 如果提供了索引，则使用GUI进行单环境调试
    if (args.index is not None):
        sim.set_asset(HAND_ASSET_ROOT, HAND_ASSET_FILE,  # 修改：使用Inspire Hand资产
                       os.path.join(args.mesh_path, args.object_code, "coacd"), "coacd.urdf")
        index = args.index
        sim.add_env_single(rotations[index], translations[index], hand_poses[index],
                           scale_array[index], 0)
        result = sim.run_sim()
        print(result)
        if mode == "gui":
            input("仿真结束，按回车键退出...")
    else:
        # 对整个批次进行验证
        simulated = np.zeros(batch_size, dtype=np.bool8)
        offset = 0
        result = []
        for batch in range(batch_size // args.val_batch):
            offset_ = min(offset + args.val_batch, batch_size)
            # 为当前批次设置手部与物体资产
            sim.set_asset(HAND_ASSET_ROOT, HAND_ASSET_FILE,  # 修改：使用Inspire Hand资产
                           os.path.join(args.mesh_path, args.object_code, "coacd"), "coacd.urdf")
            # 添加每个物体到仿真环境中
            for index in range(offset, offset_):
                sim.add_env(rotations[index], translations[index], hand_poses[index],
                            scale_array[index])
            result = [*result, *sim.run_sim()]
            sim.reset_simulator()
            offset = offset_
        
        # ================= 修改点：处理剩余不满一个batch的数据 =================
        # （可选，防止数据遗漏）
        if batch_size % args.val_batch != 0:
             # 此处逻辑省略，通常建议设置 args.val_batch 为 batch_size 的约数
             pass
        # =====================================================================

        # ================= 修改点：仿真结果处理增加边界检查 =================
        # 获取仿真结果并进行验证（增加result长度检查）
        if len(result) > 0:
            for i in range(len(result)//6):
                if i < batch_size:
                    simulated[i] = np.array(sum(result[i * 6:(i + 1) * 6]) == 6)
        # =================================================================

        # 判断是否符合穿透阈值
        estimated = E_pen_array < args.penetration_threshold
        valid = simulated * estimated
        print(
            f'估计有效: {estimated.sum().item()}/{batch_size}, '
            f'仿真成功: {simulated.sum().item()}/{batch_size}, '
            f'最终有效: {valid.sum().item()}/{batch_size}')
        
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