import os
import trimesh
import numpy as np
import argparse
from tqdm import tqdm

def normalize_mca(src, dst):
    os.makedirs(dst, exist_ok=True)
    obj_files = [f for f in os.listdir(src) if f.endswith('.obj')]
    
    print(f"正在处理 {len(obj_files)} 个模型（仅居中，不缩放）...")
    
    for obj_file in tqdm(obj_files):
        mesh = trimesh.load(os.path.join(src, obj_file), force='mesh', process=False)
        
        # 计算轴向包围盒中心
        center = mesh.bounds.mean(axis=0)
        
        # 仅执行平移：将中心移动到原点
        mesh.vertices -= center
        
        # 导出模型，保持原始尺寸
        mesh.export(os.path.join(dst, obj_file))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, default="../data/manifolds")
    parser.add_argument("--dst", type=str, default="../data/normalized_models")
    args = parser.parse_args()
    
    normalize_mca(args.src, args.dst)