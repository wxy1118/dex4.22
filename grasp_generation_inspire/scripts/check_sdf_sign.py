# 导入必要的库
import os
import sys
import torch
# 将当前目录添加到系统路径中
sys.path.append(os.path.realpath('.'))
from utils.hand_model import HandModel
from utils.object_model import ObjectModel

device = torch.device('cuda')

# 创建模型
hand_model = HandModel(
    mjcf_path='inspire3rmj/inspire_hand_r_obj.xml',
    mesh_path='inspire3rmj/meshes_obj',
    contact_points_path='inspire3rmj/contact_points.json',
    penetration_points_path='inspire3rmj/penetration_points.json',
    device=device
)

object_model = ObjectModel(
    data_root_path='../data/meshdata1',
    batch_size_each=1,
    num_samples=2000,
    device=device
)
object_model.initialize(['ddg-gd_banana_poisson_002'])

# 设置手在物体内部
hand_pose = torch.zeros(1, 3+6+hand_model.n_dofs, device=device)
hand_pose[0, :3] = torch.tensor([0.02, 0.02, 0.02])  # 放在物体中心附近
hand_model.set_parameters(hand_pose)

# 测试点：手表面点
surface_points = object_model.surface_points_tensor[0:1]  # (1, 2000, 3)

# 计算距离
distances = hand_model.cal_distance(surface_points)

print("="*60)
print("SDF符号测试")
print("="*60)
print(f"物体表面点数量: {surface_points.shape[1]}")
print(f"距离范围: {distances.min().item():.6f} ~ {distances.max().item():.6f}")
print(f"负值数量（外部）: {(distances < 0).sum().item()}")
print(f"正值数量（内部）: {(distances > 0).sum().item()}")
print(f"零值数量: {(distances == 0).sum().item()}")

# 测试手在物体外部
hand_pose[0, :3] = torch.tensor([1.0, 1.0, 1.0])  # 远离物体
hand_model.set_parameters(hand_pose)
distances2 = hand_model.cal_distance(surface_points)

print(f"\n手在远处时:")
print(f"距离范围: {distances2.min().item():.6f} ~ {distances2.max().item():.6f}")
print(f"负值数量: {(distances2 < 0).sum().item()}")
print(f"正值数量: {(distances2 > 0).sum().item()}")

print("\n结论:")
print("如果SDF计算正确：")
print("  手在物体内部 -> 大部分距离应为正值")
print("  手在物体外部 -> 大部分距离应为负值")
print("如果相反，需要修改energy.py中的E_pen计算")