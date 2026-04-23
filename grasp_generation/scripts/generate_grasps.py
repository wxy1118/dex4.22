"""
Last modified date: 2023.02.23
Author: Jialiang Zhang, Ruicheng Wang
Description: generate grasps in large-scale, use multiple graphics cards, no logging
"""

# 导入必要的库
import os
import sys

# 将当前目录添加到系统路径中
sys.path.append(os.path.realpath('.'))

# 导入各类依赖库
import argparse
import multiprocessing
import numpy as np
import torch
from tqdm import tqdm
import math
import random
import transforms3d

# 导入自定义模块
from utils.hand_model import HandModel
from utils.object_model import ObjectModel
from utils.initializations import initialize_convex_hull
from utils.energy import cal_energy
from utils.optimizer import Annealing
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d

from torch.multiprocessing import set_start_method

# 设置多进程启动方式
try:
    set_start_method('spawn')
except RuntimeError:
    pass

# 设置环境变量以避免冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
np.seterr(all='raise')

# 定义生成抓取动作的主要函数
def generate(args_list):
    args, object_code_list, id, gpu_list = args_list

    # 设置随机种子确保实验可复现
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 准备模型
    n_objects = len(object_code_list)

    # 获取当前进程的ID，并设置当前使用的GPU
    worker = multiprocessing.current_process()._identity[0]
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_list[worker - 1]
    device = torch.device('cuda')

    # 加载手部模型和物体模型
    hand_model = HandModel(
        mjcf_path='mjcf/shadow_hand_wrist_free.xml',
        mesh_path='mjcf/meshes',
        contact_points_path='mjcf/contact_points.json',
        penetration_points_path='mjcf/penetration_points.json',
        device=device
    )

    object_model = ObjectModel(
        data_root_path=args.data_root_path,
        batch_size_each=args.batch_size_each,
        num_samples=2000,  # 每个物体生成的样本数量
        device=device
    )
    object_model.initialize(object_code_list)

    # 初始化凸包（用来优化物体和手部模型之间的接触）
    initialize_convex_hull(hand_model, object_model, args)

    # ==================== 添加调试信息：初始化后检查 ====================
    print("\n" + "="*50)
    print("【Shadow手】调试信息：初始化后检查")
    print("="*50)
    
    # 1. 打印手的位置
    print(f"1. 手的位置（第一个样本）:")
    hand_pos = hand_model.hand_pose[0, :3].detach().cpu().numpy()
    print(f"   X = {hand_pos[0]:.6f}米")
    print(f"   Y = {hand_pos[1]:.6f}米")
    print(f"   Z = {hand_pos[2]:.6f}米")
    
    # 2. 打印物体的缩放
    print(f"\n2. 物体缩放信息:")
    scale = object_model.object_scale_tensor[0, 0].item()
    print(f"   缩放比例: {scale:.6f}米 ({scale*100:.2f}厘米)")
    
    # 3. 尝试获取物体表面点
    try:
        if hasattr(object_model, 'surface_points_tensor') and object_model.surface_points_tensor is not None:
            raw_points = object_model.surface_points_tensor[0].detach().cpu().numpy()
            scaled_points = raw_points * scale
            
            print(f"\n3. 物体表面点范围（缩放后）:")
            print(f"   X方向: {scaled_points[:, 0].min():.6f} ~ {scaled_points[:, 0].max():.6f} 米")
            print(f"   Y方向: {scaled_points[:, 1].min():.6f} ~ {scaled_points[:, 1].max():.6f} 米")
            print(f"   Z方向: {scaled_points[:, 2].min():.6f} ~ {scaled_points[:, 2].max():.6f} 米")
            
            obj_center = scaled_points.mean(axis=0)
            print(f"\n4. 物体中心位置:")
            print(f"   中心X = {obj_center[0]:.6f}米")
            print(f"   中心Y = {obj_center[1]:.6f}米")
            print(f"   中心Z = {obj_center[2]:.6f}米")
            
            # 计算手到物体中心的距离
            distance = np.linalg.norm(hand_pos - obj_center)
            print(f"\n5. 距离分析:")
            print(f"   手到物体中心的距离: {distance:.6f}米 ({distance*100:.2f}厘米)")
            print(f"   物体大小: 约 {scale*100:.2f}厘米")
            print(f"   手比物体大: {distance/scale:.2f}倍")
            
            # 额外调试：手的位置相对于物体中心的方向
            direction = hand_pos - obj_center
            direction_norm = direction / np.linalg.norm(direction)
            print(f"\n6. 相对方向:")
            print(f"   方向向量: ({direction[0]:.3f}, {direction[1]:.3f}, {direction[2]:.3f})")
            print(f"   归一化方向: ({direction_norm[0]:.3f}, {direction_norm[1]:.3f}, {direction_norm[2]:.3f})")
            
    except Exception as e:
        print(f"获取物体点云时出错（不影响继续运行）: {e}")
    
    print("="*50 + "\n")
    # ==================== 调试信息结束 ====================

    # 获取手部初始姿态
    hand_pose_st = hand_model.hand_pose.detach()

    # 配置优化参数
    optim_config = {
        'switch_possibility': args.switch_possibility,
        'starting_temperature': args.starting_temperature,
        'temperature_decay': args.temperature_decay,
        'annealing_period': args.annealing_period,
        'step_size': args.step_size,
        'stepsize_period': args.stepsize_period,
        'mu': args.mu,
        'device': device
    }
    # 创建退火优化器
    optimizer = Annealing(hand_model, **optim_config)

    # 计算初始能量
    weight_dict = dict(
        w_dis=args.w_dis,
        w_pen=args.w_pen,
        w_spen=args.w_spen,
        w_joints=args.w_joints,
    )
    energy, E_fc, E_dis, E_pen, E_spen, E_joints = cal_energy(hand_model, object_model, verbose=True, **weight_dict)

    # ==================== 添加调试信息：初始能量分析 ====================
    print("\n" + "="*50)
    print("【Shadow手】调试信息：初始能量分析")
    print("="*50)
    
    print(f"初始能量:")
    print(f"  总能量: {energy[0].item():.6f}")
    print(f"  力闭合能量(E_fc): {E_fc[0].item():.6f}")
    print(f"  距离能量(E_dis): {E_dis[0].item():.6f}")
    print(f"  穿透能量(E_pen): {E_pen[0].item():.6f}")
    print(f"  自穿透能量(E_spen): {E_spen[0].item():.6f}")
    print(f"  关节能量(E_joints): {E_joints[0].item():.6f}")
    
    print(f"\n力闭合能量(E_fc)解释:")
    print(f"  E_fc = {E_fc[0].item():.6f}")
    print(f"  需要 {args.n_contact} 个接触点")
    print(f"  阈值 thres_fc = {args.thres_fc}米（{args.thres_fc*100:.2f}厘米）")
    
    print(f"\n距离能量(E_dis)解释:")
    print(f"  E_dis = {E_dis[0].item():.6f}米（{E_dis[0].item()*100:.2f}厘米）")
    print(f"  阈值 thres_dis = {args.thres_dis}米（{args.thres_dis*100:.2f}厘米）")
    print(f"  应该小于阈值才合格，现在是阈值的 {E_dis[0].item()/args.thres_dis:.2f}倍")
    
    print(f"\n穿透能量(E_pen)解释:")
    print(f"  E_pen = {E_pen[0].item():.6f}")
    print(f"  权重 w_pen = {args.w_pen}")
    print(f"  阈值 thres_pen = {args.thres_pen}米（{args.thres_pen*100:.2f}厘米）")
    
    print(f"\n自穿透能量(E_spen)解释:")
    print(f"  E_spen = {E_spen[0].item():.6f}")
    print(f"  权重 w_spen = {args.w_spen}")
    
    print(f"\n关节能量(E_joints)解释:")
    print(f"  E_joints = {E_joints[0].item():.6f}")
    print(f"  权重 w_joints = {args.w_joints}")
    
    # 计算加权后的各项能量贡献
    print(f"\n加权后各项能量贡献:")
    print(f"  w_dis * E_dis = {args.w_dis * E_dis[0].item():.6f}")
    print(f"  w_pen * E_pen = {args.w_pen * E_pen[0].item():.6f}")
    print(f"  w_spen * E_spen = {args.w_spen * E_spen[0].item():.6f}")
    print(f"  w_joints * E_joints = {args.w_joints * E_joints[0].item():.6f}")
    print(f"  力闭合能量 E_fc = {E_fc[0].item():.6f}")
    
    print("="*50 + "\n")
    # ==================== 调试信息结束 ====================

    # 进行优化，逐步改进抓取动作
    energy.sum().backward(retain_graph=True)

    # 进行优化迭代
    for step in range(1, args.n_iter + 1):
        # 记录当前能量和位置（每100步）
        if step % 100 == 0:
            current_energy = energy[0].item()
            current_E_fc = E_fc[0].item()
            current_E_dis = E_dis[0].item()
            current_E_pen = E_pen[0].item()
            current_E_spen = E_spen[0].item()
            current_E_joints = E_joints[0].item()
            current_pos = hand_model.hand_pose[0, :3].clone().detach()

        s = optimizer.try_step()

        optimizer.zero_grad()
        new_energy, new_E_fc, new_E_dis, new_E_pen, new_E_spen, new_E_joints = cal_energy(hand_model, object_model, verbose=True, **weight_dict)

        new_energy.sum().backward(retain_graph=True)

        # 使用优化器判断是否接受新的步骤
        with torch.no_grad():
            accept, t = optimizer.accept_step(energy, new_energy)

            # ==================== 每100步打印一次详细信息 ====================
            if step % 100 == 0:
                accept_rate = accept.float().mean().item()
                new_pos = hand_model.hand_pose[0, :3].clone().detach()
                pos_change = torch.norm(new_pos - current_pos).item()
                
                print(f"\n【Shadow手】第{step}步优化:")
                print(f"  接受率: {accept_rate:.3f}")
                print(f"  温度: {t:.3f}")
                print(f"  位置变化: {pos_change:.6f}米")
                print(f"  总能量: {current_energy:.6f} -> {new_energy[0].item():.6f}")
                print(f"  力闭合能量: {current_E_fc:.6f} -> {new_E_fc[0].item():.6f}")
                print(f"  距离能量: {current_E_dis:.6f} -> {new_E_dis[0].item():.6f}")
                print(f"  穿透能量: {current_E_pen:.6f} -> {new_E_pen[0].item():.6f}")
                print(f"  自穿透能量: {current_E_spen:.6f} -> {new_E_spen[0].item():.6f}")
                print(f"  关节能量: {current_E_joints:.6f} -> {new_E_joints[0].item():.6f}")
                print(f"  当前手位置: X={new_pos[0]:.6f}, Y={new_pos[1]:.6f}, Z={new_pos[2]:.6f}米")
                
                # 如果有接触点，打印接触点位置
                if hand_model.contact_points is not None:
                    contact_points = hand_model.contact_points[0].detach().cpu().numpy()
                    print(f"  接触点位置（前2个）:")
                    for k in range(min(2, len(contact_points))):
                        print(f"    点{k}: ({contact_points[k,0]:.3f}, {contact_points[k,1]:.3f}, {contact_points[k,2]:.3f})")
            # ==================== 调试信息结束 ====================

            energy[accept] = new_energy[accept]
            E_dis[accept] = new_E_dis[accept]
            E_fc[accept] = new_E_fc[accept]
            E_pen[accept] = new_E_pen[accept]
            E_spen[accept] = new_E_spen[accept]
            E_joints[accept] = new_E_joints[accept]

    # 保存优化结果（这部分保持不变）
    translation_names = ['WRJTx', 'WRJTy', 'WRJTz']
    rot_names = ['WRJRx', 'WRJRy', 'WRJRz']
    joint_names = [
        'robot0:FFJ3', 'robot0:FFJ2', 'robot0:FFJ1', 'robot0:FFJ0',
        'robot0:MFJ3', 'robot0:MFJ2', 'robot0:MFJ1', 'robot0:MFJ0',
        'robot0:RFJ3', 'robot0:RFJ2', 'robot0:RFJ1', 'robot0:RFJ0',
        'robot0:LFJ4', 'robot0:LFJ3', 'robot0:LFJ2', 'robot0:LFJ1', 'robot0:LFJ0',
        'robot0:THJ4', 'robot0:THJ3', 'robot0:THJ2', 'robot0:THJ1', 'robot0:THJ0'
    ]
    for i, object_code in enumerate(object_code_list):
        data_list = []
        for j in range(args.batch_size_each):
            idx = i * args.batch_size_each + j
            scale = object_model.object_scale_tensor[i][j].item()
            hand_pose = hand_model.hand_pose[idx].detach().cpu()
            qpos = dict(zip(joint_names, hand_pose[9:].tolist()))
            rot = robust_compute_rotation_matrix_from_ortho6d(hand_pose[3:9].unsqueeze(0))[0]
            euler = transforms3d.euler.mat2euler(rot, axes='sxyz')
            qpos.update(dict(zip(rot_names, euler)))
            qpos.update(dict(zip(translation_names, hand_pose[:3].tolist())))
            hand_pose = hand_pose_st[idx].detach().cpu()
            qpos_st = dict(zip(joint_names, hand_pose[9:].tolist()))
            rot = robust_compute_rotation_matrix_from_ortho6d(hand_pose[3:9].unsqueeze(0))[0]
            euler = transforms3d.euler.mat2euler(rot, axes='sxyz')
            qpos_st.update(dict(zip(rot_names, euler)))
            qpos_st.update(dict(zip(translation_names, hand_pose[:3].tolist())))
            data_list.append(dict(
                scale=scale,
                qpos=qpos,
                qpos_st=qpos_st,
                energy=energy[idx].item(),
                E_fc=E_fc[idx].item(),
                E_dis=E_dis[idx].item(),
                E_pen=E_pen[idx].item(),
                E_spen=E_spen[idx].item(),
                E_joints=E_joints[idx].item(),
            ))
        np.save(os.path.join(args.result_path, object_code + '.npy'), data_list, allow_pickle=True)

# 主函数：解析命令行参数并启动生成过程
if __name__ == '__main__':
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser()

    # 实验设置
    parser.add_argument('--result_path', default="../data/graspdata_mjcf1", type=str)
    parser.add_argument('--data_root_path', default="../data/meshdata1", type=str)
    parser.add_argument('--object_code_list', nargs='*', type=str)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--todo', action='store_true')
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--n_contact', default=4, type=int)
    parser.add_argument('--batch_size_each', default=500, type=int)
    parser.add_argument('--max_total_batch_size', default=1000, type=int)
    parser.add_argument('--n_iter', default=6000, type=int)
    # 超参数设置
    parser.add_argument('--switch_possibility', default=0.5, type=float)
    parser.add_argument('--mu', default=0.98, type=float)
    parser.add_argument('--step_size', default=0.005, type=float)
    parser.add_argument('--stepsize_period', default=50, type=int)
    parser.add_argument('--starting_temperature', default=18, type=float)
    parser.add_argument('--annealing_period', default=30, type=int)
    parser.add_argument('--temperature_decay', default=0.95, type=float)
    parser.add_argument('--w_dis', default=100.0, type=float)
    parser.add_argument('--w_pen', default=100.0, type=float)
    parser.add_argument('--w_spen', default=10.0, type=float)
    parser.add_argument('--w_joints', default=1.0, type=float)
    # 初始化设置
    parser.add_argument('--jitter_strength', default=0.1, type=float)
    parser.add_argument('--distance_lower', default=0.2, type=float)
    parser.add_argument('--distance_upper', default=0.3, type=float)
    parser.add_argument('--theta_lower', default=-math.pi / 6, type=float)
    parser.add_argument('--theta_upper', default=math.pi / 6, type=float)
    # 能量阈值设置
    parser.add_argument('--thres_fc', default=0.3, type=float)
    parser.add_argument('--thres_dis', default=0.005, type=float)
    parser.add_argument('--thres_pen', default=0.001, type=float)

    # 解析命令行参数
    args = parser.parse_args()

    # 获取GPU列表
    gpu_list = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    print(f'gpu_list: {gpu_list}')

    # 设置随机种子
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # 创建保存路径
    if not os.path.exists(args.result_path):
        os.makedirs(args.result_path)

    if not os.path.exists(args.data_root_path):
        raise ValueError(f'data_root_path {args.data_root_path} doesn\'t exist')

    # 判断命令行参数的有效性
    if (args.object_code_list is not None) + args.all != 1:
        raise ValueError('exactly one among \'object_code_list\' \'all\' should be specified')

    if args.todo:
        with open("todo.txt", "r") as f:
            lines = f.readlines()
            object_code_list_all = [line[:-1] for line in lines]
    else:
        object_code_list_all = os.listdir(args.data_root_path)

    # 设置物体代码列表
    if args.object_code_list is not None:
        object_code_list = args.object_code_list
        if not set(object_code_list).issubset(set(object_code_list_all)):
            raise ValueError('object_code_list isn\'t a subset of dirs in data_root_path')
    else:
        object_code_list = object_code_list_all

    # 过滤掉已存在的文件
    if not args.overwrite:
        for object_code in object_code_list.copy():
            if os.path.exists(os.path.join(args.result_path, object_code + '.npy')):
                object_code_list.remove(object_code)

    # 校验批次大小设置
    if args.batch_size_each > args.max_total_batch_size:
        raise ValueError(f'batch_size_each {args.batch_size_each} should be smaller than max_total_batch_size {args.max_total_batch_size}')

    print(f'n_objects: {len(object_code_list)}')

    # 随机打乱物体代码列表
    random.seed(args.seed)
    random.shuffle(object_code_list)
    objects_each = args.max_total_batch_size // args.batch_size_each
    object_code_groups = [object_code_list[i: i + objects_each] for i in range(0, len(object_code_list), objects_each)]

    # 准备每个进程的参数
    process_args = []
    for id, object_code_group in enumerate(object_code_groups):
        process_args.append((args, object_code_group, id + 1, gpu_list))

    # 使用多GPU进行并行计算
    with multiprocessing.Pool(len(gpu_list)) as p:
        it = tqdm(p.imap(generate, process_args), total=len(process_args), desc='generating', maxinterval=1000)
        list(it)