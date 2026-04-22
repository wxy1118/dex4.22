"""
Last modified date: 2023.02.23
Author: Jialiang Zhang, Ruicheng Wang
Description: 机器人抓取优化主程序入口
             生成小规模实验，优化 ShadowHand 对多种物体的抓取姿态
"""

import os

# 切换当前工作目录到脚本所在目录，确保相对路径正确
os.chdir(os.path.dirname(__file__))

import argparse
import shutil
import numpy as np
import torch
from tqdm import tqdm
import math
import transforms3d

# 导入项目自定义模块
from utils.hand_model import HandModel
from utils.object_model import ObjectModel
from utils.initializations import initialize_convex_hull
from utils.energy import cal_energy
from utils.optimizer import Annealing
from utils.logger import Logger
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d


# ---- 准备命令行参数 ----

parser = argparse.ArgumentParser(description='机器人抓取姿态优化参数配置')
# 实验基础设置
parser.add_argument('--seed', default=1, type=int, help='随机种子，确保实验可复现')
parser.add_argument('--gpu', default="2", type=str, help='使用的GPU设备编号')
parser.add_argument('--object_code_list', default=
    [
        'sem-Car-2f28e2bd754977da8cfac9da0ff28f62',
        'sem-Car-27e267f0570f121869a949ac99a843c4',
        'sem-Car-669043a8ce40d9d78781f76a6db4ab62',
        'sem-Car-58379002fbdaf20e61a47cff24512a0',
        'sem-Car-aeeb2fb31215f3249acee38782dd9680',
    ], type=list, help='物体代码列表（COACD格式）')
parser.add_argument('--name', default='exp_2', type=str, help='实验名称，用于结果保存')
parser.add_argument('--n_contact', default=4, type=int, help='每个抓取使用的接触点数量')
parser.add_argument('--batch_size', default=128, type=int, help='每个物体的批量大小（同时优化多少个变体）')
parser.add_argument('--n_iter', default=60000, type=int, help='总优化迭代次数')

# 超参数（** 魔法参数，谨慎调整！ **）
parser.add_argument('--switch_possibility', default=0.5, type=float, help='每步重采样接触点的概率')
parser.add_argument('--mu', default=0.98, type=float, help='RMSProp动量系数')
parser.add_argument('--step_size', default=0.005, type=float, help='初始梯度步长')
parser.add_argument('--stepsize_period', default=50, type=int, help='步长衰减周期')
parser.add_argument('--starting_temperature', default=18, type=float, help='模拟退火初始温度')
parser.add_argument('--annealing_period', default=30, type=int, help='温度衰减周期')
parser.add_argument('--temperature_decay', default=0.95, type=float, help='温度衰减因子')
parser.add_argument('--w_dis', default=100.0, type=float, help='距离能量权重')
parser.add_argument('--w_pen', default=100.0, type=float, help='穿透能量权重')
parser.add_argument('--w_spen', default=10.0, type=float, help='自穿透能量权重')
parser.add_argument('--w_joints', default=1.0, type=float, help='关节限位能量权重')

# 初始化设置（抓取姿态生成）
parser.add_argument('--jitter_strength', default=0.1, type=float, help='关节角度抖动强度')
parser.add_argument('--distance_lower', default=0.2, type=float, help='初始抓取距离下限')
parser.add_argument('--distance_upper', default=0.3, type=float, help='初始抓取距离上限')
parser.add_argument('--theta_lower', default=-math.pi / 6, type=float, help='抓取方向偏离角下限')
parser.add_argument('--theta_upper', default=math.pi / 6, type=float, help='抓取方向偏离角上限')

# 能量阈值（用于筛选成功抓取）
parser.add_argument('--thres_fc', default=0.3, type=float, help='力闭合能量阈值')
parser.add_argument('--thres_dis', default=0.005, type=float, help='距离能量阈值')
parser.add_argument('--thres_pen', default=0.001, type=float, help='穿透能量阈值')

args = parser.parse_args()

# 环境设置
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'  # 避免OpenMP冲突

# 设置数值异常处理（严格模式，便于调试）
np.seterr(all='raise')
# 设置随机种子确保可复现性
np.random.seed(args.seed)
torch.manual_seed(args.seed)


# ---- 准备模型 ----

# 计算总批量大小 = 物体数量 × 每个物体的批量
total_batch_size = len(args.object_code_list) * args.batch_size

# 设置GPU设备
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('running on', device)

# 初始化手部模型（ShadowHand，带自由腕关节）
hand_model = HandModel(
    mjcf_path='mjcf/shadow_hand_wrist_free.xml',  # MuJoCo模型文件
    mesh_path='mjcf/meshes',  # 网格文件路径
    contact_points_path='mjcf/contact_points.json',  # 候选接触点配置
    penetration_points_path='mjcf/penetration_points.json',  # 自穿透检测点配置
    device=device
)

# 初始化物体模型
object_model = ObjectModel(
    data_root_path='../data/meshdata',  # 物体网格根目录
    batch_size_each=args.batch_size,  # 每个物体的批量
    num_samples=2000,  # 表面采样点数（用于穿透检测）
    device=device
)
object_model.initialize(args.object_code_list)  # 加载指定物体

# 基于凸包初始化抓取姿态
initialize_convex_hull(hand_model, object_model, args)

print('n_contact_candidates', hand_model.n_contact_candidates)  # 候选接触点数量
print('total batch size', total_batch_size)
hand_pose_st = hand_model.hand_pose.detach()  # 保存初始姿态用于对比

# 配置优化器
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
optimizer = Annealing(hand_model, **optim_config)

# 准备日志目录
try:
    shutil.rmtree(os.path.join('../data/experiments', args.name, 'logs'))
except FileNotFoundError:
    pass
os.makedirs(os.path.join('../data/experiments', args.name, 'logs'), exist_ok=True)

# 配置日志记录器（用于监控抓取质量指标）
logger_config = {
    'thres_fc': args.thres_fc,
    'thres_dis': args.thres_dis,
    'thres_pen': args.thres_pen
}
logger = Logger(log_dir=os.path.join('../data/experiments', args.name, 'logs'), **logger_config)


# ---- 记录实验配置 ----

with open(os.path.join('../data/experiments', args.name, 'output.txt'), 'w') as f:
    f.write(str(args) + '\n')


# ---- 优化循环 ----

# 能量权重字典
weight_dict = dict(
    w_dis=args.w_dis,
    w_pen=args.w_pen,
    w_spen=args.w_spen,
    w_joints=args.w_joints,
)

# 计算初始能量
energy, E_fc, E_dis, E_pen, E_spen, E_joints = cal_energy(hand_model, object_model, verbose=True, **weight_dict)

# 计算梯度（保留计算图用于后续迭代）
energy.sum().backward(retain_graph=True)
logger.log(energy, E_fc, E_dis, E_pen, E_spen, E_joints, 0, show=False)

# 主优化循环
for step in tqdm(range(1, args.n_iter + 1), desc='optimizing'):
    # 尝试一步参数更新
    s = optimizer.try_step()

    # 清空梯度
    optimizer.zero_grad()
    
    # 计算新能量
    new_energy, new_E_fc, new_E_dis, new_E_pen, new_E_spen, new_E_joints = cal_energy(hand_model, object_model, verbose=True, **weight_dict)

    # 反向传播计算梯度
    new_energy.sum().backward(retain_graph=True)

    # 根据模拟退火准则决定是否接受更新
    with torch.no_grad():
        accept, t = optimizer.accept_step(energy, new_energy)

        # 更新能量值（仅接受改进的批次）
        energy[accept] = new_energy[accept]
        E_dis[accept] = new_E_dis[accept]
        E_fc[accept] = new_E_fc[accept]
        E_pen[accept] = new_E_pen[accept]
        E_spen[accept] = new_E_spen[accept]
        E_joints[accept] = new_E_joints[accept]

        # 记录日志
        logger.log(energy, E_fc, E_dis, E_pen, E_spen, E_joints, step, show=False)


# ---- 保存结果 ----

# 手部自由度名称定义（用于保存为标准格式）
translation_names = ['WRJTx', 'WRJTy', 'WRJTz']  # 腕关节平移
rot_names = ['WRJRx', 'WRJRy', 'WRJRz']  # 腕关节旋转（欧拉角）
joint_names = [
    'robot0:FFJ3', 'robot0:FFJ2', 'robot0:FFJ1', 'robot0:FFJ0',  # 食指
    'robot0:MFJ3', 'robot0:MFJ2', 'robot0:MFJ1', 'robot0:MFJ0',  # 中指
    'robot0:RFJ3', 'robot0:RFJ2', 'robot0:RFJ1', 'robot0:RFJ0',  # 无名指
    'robot0:LFJ4', 'robot0:LFJ3', 'robot0:LFJ2', 'robot0:LFJ1', 'robot0:LFJ0',  # 小指
    'robot0:THJ4', 'robot0:THJ3', 'robot0:THJ2', 'robot0:THJ1', 'robot0:THJ0'  # 拇指
]

# 准备结果保存目录
try:
    shutil.rmtree(os.path.join('../data/experiments', args.name, 'results'))
except FileNotFoundError:
    pass
result_path = os.path.join('../data/experiments', args.name, 'results')
os.makedirs(result_path, exist_ok=True)

# 按物体保存结果
for i in range(len(args.object_code_list)):
    data_list = []
    for j in range(args.batch_size):
        idx = i * args.batch_size + j
        
        # 获取缩放因子
        scale = object_model.object_scale_tensor[i][j].item()
        
        # 处理最终姿态（优化后）
        hand_pose = hand_model.hand_pose[idx].detach().cpu()
        qpos = dict(zip(joint_names, hand_pose[9:].tolist()))  # 关节角
        
        # 将6D旋转转换为欧拉角（用于保存）
        rot = robust_compute_rotation_matrix_from_ortho6d(hand_pose[3:9].unsqueeze(0))[0]
        euler = transforms3d.euler.mat2euler(rot, axes='sxyz')
        qpos.update(dict(zip(rot_names, euler)))  # 添加旋转
        
        qpos.update(dict(zip(translation_names, hand_pose[:3].tolist())))  # 添加平移
        
        # 处理初始姿态（用于对比）
        hand_pose_st = hand_pose_st[idx].detach().cpu()
        qpos_st = dict(zip(joint_names, hand_pose_st[9:].tolist()))
        rot = robust_compute_rotation_matrix_from_ortho6d(hand_pose_st[3:9].unsqueeze(0))[0]
        euler = transforms3d.euler.mat2euler(rot, axes='sxyz')
        qpos_st.update(dict(zip(rot_names, euler)))
        qpos_st.update(dict(zip(translation_names, hand_pose_st[:3].tolist())))
        
        # 构建结果字典
        data_list.append(dict(
            scale=scale,  # 物体缩放因子
            qpos=qpos,  # 最终优化后的关节配置
            qpos_st=qpos_st,  # 初始姿态
            energy=energy[idx].item(),  # 最终能量
            E_fc=E_fc[idx].item(),  # 力闭合能量
            E_dis=E_dis[idx].item(),  # 距离能量
            E_pen=E_pen[idx].item(),  # 穿透能量
            E_spen=E_spen[idx].item(),  # 自穿透能量
            E_joints=E_joints[idx].item(),  # 关节限位能量
        ))
    
    # 保存为NumPy格式（包含元数据）
    np.save(os.path.join(result_path, args.object_code_list[i] + '.npy'), data_list, allow_pickle=True)