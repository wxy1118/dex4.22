import os
import numpy as np
import torch
import transforms3d
from tqdm import tqdm

# ================== 路径配置 ==================
# 根据你的运行环境和命令，设置相对路径
VALIDATED_GRASP_DIR = "../data/dataset_validated/3"  # 验证后的成功抓取 (正样本)
ALL_GRASP_DIR = "../data/graspdata_mca/3"               # 初始生成的全部抓取 (用于提取负样本)
OUTPUT_DIR = "../data/dexdiffuser_data"                  # 转换后供 DexDiffuser 读取的数据集保存目录

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 定义键名，严格匹配 Inspire 手的模型关节
translation_names = ['WRJTx', 'WRJTy', 'WRJTz']
rot_names = ['WRJRx', 'WRJRy', 'WRJRz']
joint_names = [
    'R_thumb_MCP_joint1', 'R_thumb_MCP_joint2', 'R_thumb_PIP_joint', 'R_thumb_DIP_joint',
    'R_index_MCP_joint', 'R_index_DIP_joint',
    'R_middle_MCP_joint', 'R_middle_DIP_joint',
    'R_ring_MCP_joint', 'R_ring_DIP_joint',
    'R_pinky_MCP_joint', 'R_pinky_DIP_joint'
]

def qpos_to_tensor(qpos):
    """将包含欧拉角的qpos字典转换为 DexDiffuser 需要的 21维 Tensor (3平移 + 6旋转 + 12关节)"""
    # 1. 提取平移 (3维)
    trans = [qpos[name] for name in translation_names]
    
    # 2. 提取并转换旋转为 6D 表示 (DexDiffuser 使用前两列构成的 6D 连续表示)
    euler_angles = [qpos[name] for name in rot_names]
    rot_mat = transforms3d.euler.euler2mat(*euler_angles, axes='sxyz')
    rot_6d = rot_mat[:, :2].T.ravel().tolist() 
    
    # 3. 提取关节角 (12维)
    joints = [qpos[name] for name in joint_names]
    
    # 合并成长度为 21 的列表并转为 Tensor
    full_pose = trans + rot_6d + joints
    return torch.tensor(full_pose, dtype=torch.float32)

def build_datasets():
    print("开始构建 DexDiffuser 格式的数据集...")
    
    # --- 用于存放 Sampler 数据 (只有成功的，正样本) ---
    succ_grasp_data = []
    succ_object_code = []
    succ_object_scales = []
    
    # --- 用于存放 Evaluator 数据 (包含成功和失败的，正负样本) ---
    eva_grasp_data = []
    eva_object_code = []
    eva_object_scales = []
    eva_labels = []

    # 获取所有验证过的物体文件
    npy_files = [f for f in os.listdir(VALIDATED_GRASP_DIR) if f.endswith('.npy')]
    
    for file_name in tqdm(npy_files, desc="处理物体数据"):
        obj_code = file_name.replace('.npy', '')
        
        # 1. 加载经过验证的成功抓取 (正样本)
        valid_file_path = os.path.join(VALIDATED_GRASP_DIR, file_name)
        try:
            valid_data = np.load(valid_file_path, allow_pickle=True)
        except Exception:
            continue
            
        # 使用平移的 xyz 坐标元组作为唯一标识，用于后续剔除负样本
        valid_qpos_signatures = set() 
        
        for grasp in valid_data:
            scale = float(grasp['scale'])
            tensor_pose = qpos_to_tensor(grasp['qpos'])
            
            # 记录唯一标识
            sig = (grasp['qpos']['WRJTx'], grasp['qpos']['WRJTy'], grasp['qpos']['WRJTz'])
            valid_qpos_signatures.add(sig)

            # 加入 Sampler (生成器) 训练集
            succ_grasp_data.append(tensor_pose)
            succ_object_code.append(obj_code)
            succ_object_scales.append(scale)
            
            # 加入 Evaluator (评估器) 训练集，标签为 1.0 (成功)
            eva_grasp_data.append(tensor_pose)
            eva_object_code.append(obj_code)
            eva_object_scales.append(scale)
            eva_labels.append(1.0)

        # 2. 加载原始抓取，挑出失败的作为负样本给 Evaluator 训练
        raw_file_path = os.path.join(ALL_GRASP_DIR, file_name)
        if os.path.exists(raw_file_path):
            raw_data = np.load(raw_file_path, allow_pickle=True)
            for grasp in raw_data:
                # 提取当前抓取的唯一标识
                sig = (grasp['qpos']['WRJTx'], grasp['qpos']['WRJTy'], grasp['qpos']['WRJTz'])
                
                # 如果这个特征不在成功的集合里，说明它是仿真失败的抓取
                if sig not in valid_qpos_signatures:
                    scale = float(grasp['scale'])
                    tensor_pose = qpos_to_tensor(grasp['qpos'])
                    
                    eva_grasp_data.append(tensor_pose)
                    eva_object_code.append(obj_code)
                    eva_object_scales.append(scale)
                    eva_labels.append(0.0) # 标签为 0.0 (失败)

    # ================= 保存 Sampler 数据集 =================
    sampler_dict = {
        'grasp_data': torch.stack(succ_grasp_data), # 形状: [N_succ, 21]
        'object_code': succ_object_code,
        'object_scales': succ_object_scales
    }
    sampler_path = os.path.join(OUTPUT_DIR, 'train_succ.pt')
    torch.save(sampler_dict, sampler_path)
    print(f"\n[Sampler 生成器数据集] 保存至 {sampler_path}")
    print(f"-> 包含 {len(succ_grasp_data)} 个正样本。")

    # ================= 保存 Evaluator 数据集 =================
    # 转换为 Tensor 格式
    eva_labels_tensor = torch.tensor(eva_labels, dtype=torch.float32)
    evaluator_dict = {
        'grasp_data': torch.stack(eva_grasp_data), # 形状: [N_all, 21]
        'object_code': eva_object_code,
        'object_scales': eva_object_scales,
        'label': eva_labels_tensor                 # 包含 0.0 和 1.0
    }
    evaluator_path = os.path.join(OUTPUT_DIR, 'eva_train.pt')
    torch.save(evaluator_dict, evaluator_path)
    
    num_succ = int(eva_labels_tensor.sum().item())
    num_fail = len(eva_labels) - num_succ
    print(f"\n[Evaluator 评估器数据集] 保存至 {evaluator_path}")
    print(f"-> 总样本数: {len(eva_labels)} (其中正样本 {num_succ} 个，负样本 {num_fail} 个)。")

if __name__ == "__main__":
    build_datasets()