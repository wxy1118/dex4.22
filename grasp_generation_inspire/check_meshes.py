
import os
import trimesh
import glob

def check_meshes(mesh_dir):
    print(f"正在检查目录: {mesh_dir}")
    # 获取目录下所有 .obj 文件
    obj_files = glob.glob(os.path.join(mesh_dir, "*.obj"))
    
    if not obj_files:
        print("❌ 未找到任何 .obj 文件！请检查路径。")
        return

    print(f"{'文件名':<30} | {'封闭性 (Watertight)':<20} | {'法线一致性':<15} | {'欧拉示性数'}")
    print("-" * 80)

    all_good = True
    for obj_file in obj_files:
        try:
            # 加载网格
            mesh = trimesh.load(obj_file, process=False) # process=False 防止自动修复掩盖问题
            
            is_watertight = mesh.is_watertight
            is_consistent = mesh.is_winding_consistent
            euler_number = mesh.euler_number
            
            file_name = os.path.basename(obj_file)
            
            # 打印状态
            status_icon = "✅" if is_watertight else "❌"
            print(f"{file_name:<30} | {status_icon} {str(is_watertight):<17} | {str(is_consistent):<15} | {euler_number}")
            
            if not is_watertight:
                all_good = False
                
        except Exception as e:
            print(f"❌ 无法加载 {os.path.basename(obj_file)}: {e}")

    print("-" * 80)
    if all_good:
        print("✨ 所有网格都是封闭的 (Watertight)！SDF计算应该正常。")
        print("如果E_pen还是0，那可能是法线反了 (Inside-out)。")
    else:
        print("⚠️ 警告：发现非封闭网格！这会导致穿透检测失效。")
        print("请使用 ManifoldPlus 或 MeshLab 修复这些模型。")

if __name__ == "__main__":
    # 指定您的 mesh 路径
    mesh_path = "inspire3rmj/meshes_obj"
    check_meshes(mesh_path)