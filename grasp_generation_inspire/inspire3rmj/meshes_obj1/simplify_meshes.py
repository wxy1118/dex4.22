import open3d as o3d
import os
import glob

# 目标面数：对于碰撞检测，通常 500-1000 就足够了
TARGET_TRIANGLES = 800

def simplify_mesh(file_path):
    print(f"处理: {file_path}")
    
    # 读取网格
    mesh = o3d.io.read_triangle_mesh(file_path)
    
    # 检查当前面数
    original_triangles = len(mesh.triangles)
    if original_triangles <= TARGET_TRIANGLES:
        print(f"  - 面数 ({original_triangles}) 已足够少，跳过。")
        return

    # 使用二次误差度量 (Quadric Error Metric) 进行简化
    mesh_smp = mesh.simplify_quadric_decimation(target_number_of_triangles=TARGET_TRIANGLES)
    
    # 检查是否导致非封闭（简化有时会破坏封闭性，需要小心）
    # Open3D 的 is_watertight 有时比较严格，我们主要关注面数减少
    
    # 保存覆盖原文件
    o3d.io.write_triangle_mesh(file_path, mesh_smp)
    print(f"  - 简化完成: {original_triangles} -> {len(mesh_smp.triangles)} 面")

if __name__ == "__main__":
    # 获取当前目录下所有 obj 文件
    files = glob.glob("*.obj")
    
    print(f"开始简化网格，目标面数: {TARGET_TRIANGLES}")
    for f in files:
        simplify_mesh(f)
        
    print("所有网格处理完毕。建议再次运行 check_meshes.py 确认封闭性。")