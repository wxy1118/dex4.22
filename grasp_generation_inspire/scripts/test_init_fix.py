
import torch
import numpy as np
import sys
import os

# 将当前目录添加到系统路径中
sys.path.append(os.path.realpath('.'))

from utils.hand_model import HandModel
from utils.object_model import ObjectModel

# 创建测试用的args
class TestArgs:
    distance_lower = 0.05
    distance_upper = 0.08
    theta_lower = -np.pi/6
    theta_upper = np.pi/6
    jitter_strength = 0.3
    n_contact = 4

# 创建模型
device = torch.device('cuda')
hand_model = HandModel(
    mjcf_path='inspire3rmj/inspire_hand_r_obj.xml',
    mesh_path='inspire3rmj/meshes_obj',
    contact_points_path='inspire3rmj/contact_points.json',
    penetration_points_path='inspire3rmj/penetration_points.json',
    device=device
)

object_model = ObjectModel(
    data_root_path='../data/meshdata1',
    batch_size_each=4,  # 测试4个
    num_samples=2000,
    device=device
)
object_model.initialize(['ddg-gd_banana_poisson_002'])

# 手动调用初始化函数
from utils.initializations import initialize_convex_hull
args = TestArgs()
initialize_convex_hull(hand_model, object_model, args)

# 检查结果
print("="*60)
print("初始化修复测试")
print("="*60)
print(f"手的位置（前4个样本）:")
for i in range(4):
    pos = hand_model.hand_pose[i, :3].detach().cpu().numpy()
    print(f"  样本{i}: X={pos[0]:.3f}, Y={pos[1]:.3f}, Z={pos[2]:.3f}米")

# 计算到物体中心的距离
object_center = np.array([0.018, 0.016, 0.000])  # 从之前打印得知
for i in range(4):
    pos = hand_model.hand_pose[i, :3].detach().cpu().numpy()
    distance = np.linalg.norm(pos - object_center)
    print(f"  样本{i}到物体中心距离: {distance:.3f}米 ({distance*100:.1f}厘米)")

# 计算接触点到物体表面的距离
if hand_model.contact_points is not None:
    contact_points = hand_model.contact_points.detach().cpu().numpy()
    print(f"\n接触点位置（第一个样本，4个接触点）:")
    for j in range(4):
        print(f"  接触点{j}: ({contact_points[0,j,0]:.3f}, {contact_points[0,j,1]:.3f}, {contact_points[0,j,2]:.3f})")