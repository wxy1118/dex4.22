import os
import shutil

def remove_incomplete_model_folders(root_dir):
    """
    删除缺少 decomposed.obj 文件的模型文件夹
    :param root_dir: meshdata 目录的路径
    """
    total_folders = 0
    incomplete_folders = 0
    removed_folders = 0
    
    print(f"开始扫描目录: {root_dir}")
    
    # 遍历所有物体文件夹
    for object_dir in os.listdir(root_dir):
        object_path = os.path.join(root_dir, object_dir)
        if not os.path.isdir(object_path):
            continue
            
        total_folders += 1
        obj_file = os.path.join(object_path, "coacd", "decomposed.obj")
        
        # 检查关键文件是否存在
        if not os.path.exists(obj_file):
            incomplete_folders += 1
            print(f"缺失文件: {object_dir} - 即将删除")
            
            try:
                # 删除整个物体文件夹
                shutil.rmtree(object_path)
                removed_folders += 1
                print(f"成功删除: {object_dir}")
            except Exception as e:
                print(f"删除失败: {object_dir} - {str(e)}")
        else:
            # 可选：输出保留的文件夹
            # print(f"完整保留: {object_dir}")
            pass
    
    # 打印总结报告
    print("\n" + "="*50)
    print(f"扫描完成!")
    print(f"总文件夹数: {total_folders}")
    print(f"不完整文件夹数: {incomplete_folders}")
    print(f"已删除文件夹数: {removed_folders}")
    print(f"保留文件夹数: {total_folders - incomplete_folders}")
    print("="*50)

if __name__ == "__main__":
    # 设置你的 meshdata 目录路径
    meshdata_path = "../data/meshdata"
    
    # 确认路径存在
    if not os.path.exists(meshdata_path):
        print(f"错误: 路径不存在 - {meshdata_path}")
        exit(1)
    
    # 运行清理程序
    remove_incomplete_model_folders(meshdata_path)