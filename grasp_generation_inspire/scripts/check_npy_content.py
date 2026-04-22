import numpy as np
import sys
import os

# 检查Shadow手的结果
shadow_path = '../data/graspdata_mjcf1/2/ddg-gd_banana_poisson_002.npy'
print(f"检查Shadow手文件: {shadow_path}")

if os.path.exists(shadow_path):
    shadow_data = np.load(shadow_path, allow_pickle=True)
    print(f"Shadow手: 共有 {len(shadow_data)} 个样本")
    
    # 打印前5个样本的位置
    for i in range(min(5, len(shadow_data))):
        qpos = shadow_data[i]['qpos']
        print(f"  样本{i}: X={qpos['WRJTx']:.6f}, Y={qpos['WRJTy']:.6f}, Z={qpos['WRJTz']:.6f}")
else:
    print(f"Shadow手文件不存在: {shadow_path}")

print("\n" + "="*70 + "\n")

# 检查Inspire手的结果
inspire_path = '../data/graspdata_129/3/ddg-gd_banana_poisson_002.npy'
print(f"检查Inspire手文件: {inspire_path}")

if os.path.exists(inspire_path):
    inspire_data = np.load(inspire_path, allow_pickle=True)
    print(f"Inspire手: 共有 {len(inspire_data)} 个样本")
    
    # 打印前5个样本的位置
    for i in range(min(5, len(inspire_data))):
        qpos = inspire_data[i]['qpos']
        print(f"  样本{i}: X={qpos['WRJTx']:.6f}, Y={qpos['WRJTy']:.6f}, Z={qpos['WRJTz']:.6f}")
        
        # 如果有初始位置，也打印
        if 'qpos_st' in inspire_data[i]:
            qpos_st = inspire_data[i]['qpos_st']
            print(f"       初始位置: X={qpos_st['WRJTx']:.6f}, Y={qpos_st['WRJTy']:.6f}, Z={qpos_st['WRJTz']:.6f}")
else:
    print(f"Inspire手文件不存在: {inspire_path}")