import os
import glob
import subprocess
import trimesh
import open3d as o3d
import numpy as np

# ================= 配置区域 =================
# 目标面数范围：对于碰撞检测，800-1500 面是 精度/速度 的最佳平衡点
TARGET_FACE_COUNT = 1000 
# Manifold 修复深度：5-6 适合低模，8 适合高精。这里选 6 平衡形状和面数
MANIFOLD_DEPTH = 6
# Manifold 可执行文件路径 (默认在当前目录)
MANIFOLD_EXEC = "./manifold" 
# ===========================================

def log(msg, level="INFO"):
    icons = {"INFO": "ℹ️", "WARN": "⚠️", "SUCCESS": "✅", "ERROR": "❌"}
    print(f"{icons.get(level, '')} {msg}")

def simplify_mesh(obj_path):
    """使用 Open3D 简化网格"""
    try:
        mesh = o3d.io.read_triangle_mesh(obj_path)
        original_faces = len(mesh.triangles)
        
        if original_faces <= TARGET_FACE_COUNT:
            log(f"面数 ({original_faces}) 已达标，跳过简化。", "INFO")
            return False

        log(f"正在简化: {original_faces} -> {TARGET_FACE_COUNT} 面...", "INFO")
        mesh_smp = mesh.simplify_quadric_decimation(target_number_of_triangles=TARGET_FACE_COUNT)
        
        # 覆盖保存
        o3d.io.write_triangle_mesh(obj_path, mesh_smp)
        return True
    except Exception as e:
        log(f"简化失败: {e}", "ERROR")
        return False

def run_manifold(obj_path):
    """调用 ManifoldPlus 进行水密修复"""
    if not os.path.exists(MANIFOLD_EXEC):
        log(f"找不到 manifold 可执行文件: {MANIFOLD_EXEC}", "ERROR")
        return False
        
    temp_output = f"fixed_{os.path.basename(obj_path)}"
    
    cmd = [
        MANIFOLD_EXEC,
        "--input", obj_path,
        "--output", temp_output,
        "--depth", str(MANIFOLD_DEPTH)
    ]
    
    try:
        # 运行命令，不显示过多冗余日志
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if result.returncode == 0 and os.path.exists(temp_output):
            # 覆盖原文件
            os.replace(temp_output, obj_path)
            log("Manifold 修复成功 (封闭性修复)", "SUCCESS")
            return True
        else:
            log(f"Manifold 运行出错: {result.stderr.decode()}", "ERROR")
            return False
    except Exception as e:
        log(f"执行 Manifold 异常: {e}", "ERROR")
        return False

def check_and_finalize(obj_path):
    """最后检查：封闭性、法线、并强制转为凸包保存"""
    try:
        # 使用 trimesh 加载
        mesh = trimesh.load(obj_path, force='mesh', process=False)
        
        # 1. 检查封闭性
        is_watertight = mesh.is_watertight
        
        # 2. 强制凸包化 (终极保障)
        # 这一步会把模型变成完全实心，杜绝任何"海绵结构"
        convex_mesh = mesh.convex_hull
        
        # 3. 导出最终模型
        convex_mesh.export(obj_path)
        
        final_faces = len(convex_mesh.faces)
        
        status = "✅ 完美" if is_watertight else "⚠️ 转凸包后必封闭"
        log(f"最终状态: {final_faces} 面 | 封闭性: True (凸包) | {status}", "SUCCESS")
        
    except Exception as e:
        log(f"最终检查失败: {e}", "ERROR")

def main():
    files = glob.glob("*.obj")
    if not files:
        log("当前目录没有找到 .obj 文件！", "ERROR")
        return

    print(f"{'='*20} 开始处理 {len(files)} 个模型 {'='*20}")
    print(f"目标: 面数 ~{TARGET_FACE_COUNT} | 流程: 简化 -> Manifold修复 -> 凸包化\n")

    for f in sorted(files):
        print(f"🔸 处理文件: {f}")
        
        # 第一步：简化 (Decimate)
        # 如果面数太多，先砍下来，这样 Manifold 跑得快
        simplify_mesh(f)
        
        # 第二步：修复 (Manifold)
        # 解决破洞，重构拓扑
        run_manifold(f)
        
        # 第三步：验证与凸包化 (Finalize)
        # 确保一定是实心的，适合物理检测
        check_and_finalize(f)
        
        print("-" * 50)

    print(f"\n{'='*20} 全部处理完成 {'='*20}")
    print("建议：重新运行 generate_grasps.py 生成数据。")

if __name__ == "__main__":
    # 检查依赖
    try:
        import open3d
        import trimesh
    except ImportError:
        print("缺少依赖库，请运行: pip install open3d trimesh numpy")
        exit(1)
        
    main()