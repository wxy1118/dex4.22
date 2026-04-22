import os
import glob
import subprocess
import trimesh
import open3d as o3d
import numpy as np
import shutil

# ================= 配置区域 =================
# 目标面数：对于物理/SDF计算，800-1500 是黄金区间
TARGET_FACE_COUNT = 1000 
# Manifold 修复深度：5-6 适合低模，越高细节越好但面数越多
MANIFOLD_DEPTH = 6
# Manifold 可执行文件路径
MANIFOLD_EXEC = "./manifold" 
# ===========================================

def log(msg, level="INFO"):
    icons = {"INFO": "ℹ️", "WARN": "⚠️", "SUCCESS": "✅", "ERROR": "❌", "PHASE": "🔄"}
    print(f"{icons.get(level, '')} {msg}")

def get_mesh_status(obj_path):
    """读取网格状态：面数、是否封闭"""
    try:
        # 使用 trimesh 检查几何属性
        mesh = trimesh.load(obj_path, force='mesh', process=False)
        return len(mesh.faces), mesh.is_watertight
    except Exception as e:
        return -1, False

def simplify_mesh(obj_path, target_faces):
    """使用 Open3D 简化网格"""
    try:
        mesh = o3d.io.read_triangle_mesh(obj_path)
        if not mesh.has_triangles():
            return False
            
        # 二次误差度量简化
        mesh_smp = mesh.simplify_quadric_decimation(target_number_of_triangles=target_faces)
        
        # 覆盖保存
        o3d.io.write_triangle_mesh(obj_path, mesh_smp)
        return True
    except Exception as e:
        log(f"Open3D 简化出错: {e}", "ERROR")
        return False

def run_manifold(obj_path, depth):
    """调用 ManifoldPlus 进行修复 (修复破洞/法线/非流形)"""
    if not os.path.exists(MANIFOLD_EXEC):
        log("找不到 manifold 程序，请确认路径！", "ERROR")
        return False
        
    temp_output = f"fixed_{os.path.basename(obj_path)}"
    
    cmd = [
        MANIFOLD_EXEC,
        "--input", obj_path,
        "--output", temp_output,
        "--depth", str(depth)
    ]
    
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if os.path.exists(temp_output):
            os.replace(temp_output, obj_path)
            return True
        return False
    except Exception as e:
        log(f"Manifold 执行出错: {e}", "ERROR")
        return False

def process_single_file(f):
    print(f"\n🔸 处理文件: {f}")
    
    # --- 阶段 1: 初始检查与预简化 ---
    faces, is_watertight = get_mesh_status(f)
    log(f"初始状态: {faces} 面 | 封闭: {is_watertight}", "INFO")
    
    # 如果面数过多(>3000)，先砍一刀，不然 Manifold 会很慢
    if faces > 3000:
        log("面数过高，执行预简化...", "PHASE")
        simplify_mesh(f, target_faces=1500)
    
    # --- 阶段 2: Manifold 核心修复 ---
    # 这一步是必须的，为了保证 SDF 计算正确（法线统一、无破洞）
    log(f"执行 Manifold 修复 (Depth={MANIFOLD_DEPTH})...", "PHASE")
    if run_manifold(f, depth=MANIFOLD_DEPTH):
        faces_after_fix, is_watertight_fix = get_mesh_status(f)
        log(f"修复后状态: {faces_after_fix} 面 | 封闭: {is_watertight_fix}", "INFO")
    else:
        log("Manifold 修复失败，跳过后续步骤", "ERROR")
        return

    # --- 阶段 3: 后期面数控制 ---
    # Manifold 经常会导致面数暴涨，如果超过目标太多，需要再次简化
    # 但要注意：简化可能会破坏封闭性，所以要小心
    if faces_after_fix > TARGET_FACE_COUNT * 1.5:
        log(f"修复后面数超标 ({faces_after_fix}), 执行最终简化...", "PHASE")
        
        # 备份一下，万一简化把模型搞破了，还能还原
        backup_path = f"{f}.bak"
        shutil.copy(f, backup_path)
        
        simplify_mesh(f, target_faces=TARGET_FACE_COUNT)
        
        # 检查简化后是否还是封闭的
        final_faces, final_watertight = get_mesh_status(f)
        
        if final_watertight:
            log(f"简化成功且保持封闭: {final_faces} 面", "SUCCESS")
            os.remove(backup_path) # 删除备份
        else:
            log(f"⚠️ 警告: 简化破坏了封闭性！回滚到 Manifold 版本。", "WARN")
            shutil.move(backup_path, f) # 回滚
            final_faces = faces_after_fix
            final_watertight = is_watertight_fix

    # --- 最终报告 ---
    end_faces, end_watertight = get_mesh_status(f)
    if end_watertight:
        log(f"✅ 最终合格: {end_faces} 面 | 封闭: True", "SUCCESS")
    else:
        log(f"❌ 最终不合格: {end_faces} 面 | 封闭: False (建议手动检查)", "ERROR")

def main():
    files = glob.glob("*.obj")
    if not files:
        log("当前目录没有找到 .obj 文件", "ERROR")
        return

    print(f"{'='*20} 开始处理 {len(files)} 个模型 (保留几何形状版) {'='*20}")
    
    for f in sorted(files):
        if "fixed_" in f: continue # 跳过中间文件
        process_single_file(f)

    print(f"\n{'='*20} 全部处理完成 {'='*20}")
    print("注意：由于没有强制凸包，请务必再次运行 generate_grasps.py 的 Debug 模式")
    print("查看 SDF 的 Min/Max 值，以确定 energy.py 是否需要调整正负号。")

if __name__ == "__main__":
    main()