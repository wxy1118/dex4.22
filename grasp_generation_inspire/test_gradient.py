import torch
from utils.hand_model import HandModel
from utils.object_model import ObjectModel
import numpy as np

# 简单测试SDF梯度
device = torch.device('cuda')
hand_model = HandModel(
    mjcf_path='inspire3rmj/inspire_hand_r_obj.xml',
    mesh_path='inspire3rmj/meshes_obj',
    contact_points_path='inspire3rmj/contact_points.json',
    penetration_points_path='inspire3rmj/penetration_points.json',
    device=device
)

# 初始化手位置
hand_pose = torch.randn(1, 3+6+hand_model.n_dofs, device=device, requires_grad=True)
hand_model.set_parameters(hand_pose)

# 创建一些测试点
test_points = torch.randn(1, 10, 3, device=device)

# 计算SDF
print("计算SDF...")
distances = hand_model.cal_distance(test_points)
print(f"SDF形状: {distances.shape}")
print(f"SDF值: {distances}")

# 计算梯度
loss = distances.mean()
loss.backward()

# 检查梯度
if hand_pose.grad is not None:
    print(f"梯度存在，范数: {hand_pose.grad.norm().item()}")
else:
    print("警告：梯度为None！")

# 手动计算数值梯度检查
print("\n数值梯度检查...")
eps = 1e-4
for i in range(3):  # 只检查前3个平移参数
    hand_pose_plus = hand_pose.clone()
    hand_pose_plus[0, i] += eps
    hand_model.set_parameters(hand_pose_plus)
    loss_plus = hand_model.cal_distance(test_points).mean()
    
    hand_pose_minus = hand_pose.clone()
    hand_pose_minus[0, i] -= eps
    hand_model.set_parameters(hand_pose_minus)
    loss_minus = hand_model.cal_distance(test_points).mean()
    
    numerical_grad = (loss_plus - loss_minus) / (2 * eps)
    print(f"参数{i}数值梯度: {numerical_grad.item()}")