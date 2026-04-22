import trimesh
import os
import glob

# 获取所有 STL 文件（包括大写和小写扩展名）
stl_files = glob.glob('meshes/*.stl') + glob.glob('meshes/*.STL')

# 创建 OBJ 目录（如果不存在）
obj_dir = 'meshes_obj'
if not os.path.exists(obj_dir):
    os.makedirs(obj_dir)

# 转换每个 STL 文件为 OBJ
for stl_file in stl_files:
    print(f"Converting {stl_file}...")
    try:
        mesh = trimesh.load(stl_file)
        # 生成 OBJ 文件名（保持原名，只更改扩展名）
        base_name = os.path.basename(stl_file).rsplit('.', 1)[0]  # 移除扩展名
        obj_file = os.path.join(obj_dir, f"{base_name}.obj")
        mesh.export(obj_file)
        print(f"Successfully converted {stl_file} to {obj_file}")
    except Exception as e:
        print(f"Failed to convert {stl_file}: {e}")

print("Conversion completed!")