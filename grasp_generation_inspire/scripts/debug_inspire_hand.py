# debug_inspire_hand.py
import sys
sys.path.append('/home/shu5/wxy/DexGraspNet-main/grasp_generation_inspire')

from grasp_generation_inspire.utils.hand_model_capsule import HandModel

# 加载 Inspire 手模型
hand_model = HandModel(
    mjcf_path='inspire3rmj/inspire_hand_r_obj.xml',
    mesh_path='inspire3rmj/meshes_obj',
    contact_points_path='inspire3rmj/contact_points.json',
    penetration_points_path='inspire3rmj/penetration_points.json',
    device='cpu'
)

print("=== 检查所有链接和几何参数 ===")
for link_name, mesh_data in hand_model.mesh.items():
    print(f"\n链接: {link_name}")
    print(f"  顶点数: {len(mesh_data['vertices'])}")
    print(f"  面数: {len(mesh_data['faces'])}")
    
    if 'geom_param' in mesh_data:
        print(f"  几何参数: {mesh_data['geom_param']}")
        if mesh_data['geom_param'] is not None:
            print(f"    半径: {mesh_data['geom_param'][0] if len(mesh_data['geom_param']) > 0 else 'N/A'}")
            print(f"    高度: {mesh_data['geom_param'][1] if len(mesh_data['geom_param']) > 1 else 'N/A'}")
    else:
        print(f"  几何参数: 未找到")
    
    if 'face_verts' in mesh_data:
        print(f"  有 face_verts (网格SDF)")

print(f"\n=== 总链接数: {len(hand_model.mesh)} ===")
print(f"=== 关节数: {hand_model.n_dofs} ===")
print("关节名称:", hand_model.chain.get_joint_parameter_names())