import os
import torch
import numpy as np
import trimesh
from bps_torch.bps import bps_torch
from tqdm import tqdm

# ================== 路径配置 ==================
MESH_DIR = "../data/meshdata"
OUTPUT_PATH = "../data/dexdiffuser_data/obj_bps_dist_full.pt"

# 【修改点】：这次我们读取包含全部 901 个物体的 eva_train.pt
EVA_TRAIN_PATH = "../data/dexdiffuser_data/eva_train.pt"

# 请确保这是你正确的 basis 路径
BASIS_PATH = "/home/shu5/wxy/DexDiffuser_inspire/models/basis_point_set.npy"

# ================== 初始化 BPS ==================
if not os.path.exists(BASIS_PATH):
    raise FileNotFoundError(f"找不到基准点文件: {BASIS_PATH}")

print("正在初始化 BPS 编码器...")
basis_bps_set = np.load(BASIS_PATH)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
bps = bps_torch(n_bps_points=4096, n_dims=3, custom_basis=basis_bps_set)

# ================== 视点与参数设置 ==================
scales = [0.06, 0.08, 0.10, 0.12, 0.15]
num_views = 10

def fibonacci_sphere(samples=10):
    phi = np.pi * (3. - np.sqrt(5.))  
    y = 1 - (np.arange(samples) / float(samples - 1)) * 2  
    radius = np.sqrt(1 - y * y)  
    theta = phi * np.arange(samples)  
    x = np.cos(theta) * radius
    z = np.sin(theta) * radius
    return np.vstack((x, y, z)).T

camera_positions = fibonacci_sphere(num_views)

def get_partial_point_cloud(mesh, cam_pos, n_points=1024):
    points, face_indices = trimesh.sample.sample_surface(mesh, n_points * 10)
    normals = mesh.face_normals[face_indices]
    
    view_dirs = cam_pos - points
    view_dirs = view_dirs / np.linalg.norm(view_dirs, axis=1, keepdims=True)
    
    visible_mask = np.sum(normals * view_dirs, axis=1) > 0
    visible_points = points[visible_mask]
    
    if len(visible_points) >= n_points:
        indices = np.random.choice(len(visible_points), n_points, replace=False)
        return visible_points[indices]
    else:
        return visible_points[np.random.choice(len(visible_points), n_points, replace=True)]

# ================== 主循环 ==================
def main():
    if not os.path.exists(EVA_TRAIN_PATH):
        raise FileNotFoundError(f"找不到 {EVA_TRAIN_PATH}，请确保已经运行过转换脚本")
        
    # 【修改点】：从 eva_train.pt 提取物体的并集
    eva_data = torch.load(EVA_TRAIN_PATH)
    obj_codes = list(set(eva_data['object_code']))
    print(f"共发现 {len(obj_codes)} 个需要处理的物体（应该为901个），开始生成 BPS 特征...")

    obj_bps_dict = {}

    for obj_code in tqdm(obj_codes):
        mesh_path = os.path.join(MESH_DIR, obj_code, "coacd", "decomposed.obj")
        if not os.path.exists(mesh_path):
            continue
            
        try:
            mesh = trimesh.load(mesh_path, force='mesh')
            if isinstance(mesh, trimesh.Scene):
                mesh = trimesh.util.concatenate([g for g in mesh.geometry.values()])
            
            mesh.apply_translation(-mesh.bounding_box.centroid)
        except Exception as e:
            print(f"读取网格 {obj_code} 失败: {e}")
            continue

        obj_bps_dict[obj_code] = {}
        
        for scale in scales:
            scaled_mesh = mesh.copy()
            scaled_mesh.apply_scale(scale)
            
            scale_str = f"{scale:.2f}"
            if scale_str == '0.10':
                scale_str = '0.1' 
                
            bps_features = []
            cam_distance = scaled_mesh.bounding_box.extents.max() * 2 
            
            for cam_pos in camera_positions:
                real_cam_pos = cam_pos * cam_distance
                partial_pc = get_partial_point_cloud(scaled_mesh, real_cam_pos, n_points=1024)
                
                partial_pc_tensor = torch.tensor(partial_pc, dtype=torch.float32).unsqueeze(0).to(device)
                with torch.no_grad():
                    bps_enc = bps.encode(partial_pc_tensor, feature_type=['dists'])['dists']
                
                bps_features.append(bps_enc.squeeze(0).cpu())
                
            obj_bps_dict[obj_code][scale_str] = torch.stack(bps_features)

    torch.save(obj_bps_dict, OUTPUT_PATH)
    print(f"\n全部完成！BPS 特征已保存至: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()