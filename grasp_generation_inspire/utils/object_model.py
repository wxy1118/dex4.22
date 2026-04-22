"""
Last modified date: 2023.02.23
Author: Ruicheng Wang, Jialiang Zhang
Description: Class ObjectModel
"""

import os
import trimesh as tm
import plotly.graph_objects as go
import torch
import pytorch3d.structures
import pytorch3d.ops
import numpy as np

from torchsdf import index_vertices_by_faces, compute_sdf


class ObjectModel:
    """
    3D物体模型类,用于加载、处理和可视化物体网格,以及计算点到网格的有向距离场(SDF)。
    
    主要功能：
    - 加载COACD分解后的物体网格
    - 随机生成物体缩放比例
    - 采样物体表面点(使用最远点采样FPS)
    - 计算手接触点到物体表面的有向距离和法向量
    - 提供plotly可视化接口
    """

    def __init__(self, data_root_path, batch_size_each, num_samples=2000, device="cuda"):
        """
        初始化ObjectModel
        
        Parameters
        ----------
        data_root_path: str
            物体网格文件的根目录路径，每个物体应有独立的子目录
        batch_size_each: int
            每个物体的批量大小（为每个物体生成多少个变体）
        num_samples: int
            使用最远点采样(FPS)从物体表面采样的点数
        device: str | torch.Device
            PyTorch张量使用的计算设备(cuda/cpu)
        """

        self.device = device
        self.batch_size_each = batch_size_each
        self.data_root_path = data_root_path
        self.num_samples = num_samples

        # 物体标识列表
        self.object_code_list = None
        # 每个物体实例的缩放比例张量 (n_objects, batch_size_each)
        self.object_scale_tensor = None
        # 加载的trimesh网格对象列表
        self.object_mesh_list = None
        # 预处理的顶点面片列表，用于SDF计算
        self.object_face_verts_list = None
        # 预定义的缩放比例选项
        self.scale_choice = torch.tensor([0.06, 0.08, 0.1, 0.12, 0.15], dtype=torch.float, device=self.device)

    def initialize(self, object_code_list):
        """
        使用物体列表初始化模型
        
        主要步骤：
        1. 为每个物体随机选择缩放比例（支持批量）
        2. 加载COACD分解后的OBJ网格文件
        3. 预处理顶点面片数据
        4. 采样表面点（如果需要）
        
        Parameters
        ----------
        object_code_list: list | str
            物体代码列表（如['mug', 'bottle']），或单个物体代码字符串
        """
        # 确保输入是列表格式
        if not isinstance(object_code_list, list):
            object_code_list = [object_code_list]
        
        self.object_code_list = object_code_list
        self.object_scale_tensor = []
        self.object_mesh_list = []
        self.object_face_verts_list = []
        self.surface_points_tensor = []
        
        # 遍历每个物体进行初始化
        for object_code in object_code_list:
            # 随机选择缩放比例 (batch_size_each,)，增加数据多样性
            self.object_scale_tensor.append(
                self.scale_choice[torch.randint(0, self.scale_choice.shape[0], (self.batch_size_each, ), device=self.device)]
            )
            
            # 加载COACD分解后的网格文件（分解为凸部件以支持高效碰撞检测）
            mesh_path = os.path.join(self.data_root_path, object_code, "coacd", "decomposed.obj")
            self.object_mesh_list.append(tm.load(mesh_path, force="mesh", process=False))
            
            # 预处理顶点面片数据，用于SDF计算
            object_verts = torch.Tensor(self.object_mesh_list[-1].vertices).to(self.device)
            object_faces = torch.Tensor(self.object_mesh_list[-1].faces).long().to(self.device)
            self.object_face_verts_list.append(index_vertices_by_faces(object_verts, object_faces))
            
            # 如果启用表面点采样
            if self.num_samples != 0:
                # 转换网格数据到PyTorch3D格式
                vertices = torch.tensor(self.object_mesh_list[-1].vertices, dtype=torch.float, device=self.device)
                faces = torch.tensor(self.object_mesh_list[-1].faces, dtype=torch.float, device=self.device)
                mesh = pytorch3d.structures.Meshes(vertices.unsqueeze(0), faces.unsqueeze(0))
                
                # 密集采样点云（100倍目标数量）
                dense_point_cloud = pytorch3d.ops.sample_points_from_meshes(mesh, num_samples=100 * self.num_samples)
                
                # 使用最远点采样(FPS)获取均匀分布的表面点
                surface_points = pytorch3d.ops.sample_farthest_points(dense_point_cloud, K=self.num_samples)[0][0]
                surface_points.to(dtype=float, device=self.device)
                self.surface_points_tensor.append(surface_points)
        
        # 将缩放比例列表堆叠为张量 (n_objects, batch_size_each)
        self.object_scale_tensor = torch.stack(self.object_scale_tensor, dim=0)
        
        # 将表面点列表堆叠并扩展为 (n_objects * batch_size_each, num_samples, 3)
        if self.num_samples != 0:
            self.surface_points_tensor = torch.stack(self.surface_points_tensor, dim=0).repeat_interleave(self.batch_size_each, dim=0)

    def cal_distance(self, x, with_closest_points=False):
        """
        计算手接触点到物体网格的有向距离(SDF)和接触法向量
        
        重要说明：
        - 距离定义：内部为正，外部为负（与常规SDF相反）
        - 支持批量计算，自动应用物体缩放
        - 使用自定义的Kaolin SDF计算包
        
        Parameters
        ----------
        x: (B, `n_contact`, 3) torch.Tensor
            手接触点坐标，B是总批量大小（=物体数*batch_size_each）
        with_closest_points: bool
            是否额外返回物体表面上最近的点
        
        Returns
        -------
        distance: (B, `n_contact`) torch.Tensor
            有向距离值（内部为正，外部为负）
        normals: (B, `n_contact`, 3) torch.Tensor
            接触法向量（指向物体内部）
        closest_points: (B, `n_contact`, 3) torch.Tensor
            物体表面上最近的点（仅当with_closest_points=True时返回）
        """
        _, n_points, _ = x.shape
        
        # 重塑输入以匹配物体批量结构 (n_objects, batch_size_each*n_contact, 3)
        x = x.reshape(-1, self.batch_size_each * n_points, 3)
        
        distance = []
        normals = []
        closest_points = []
        
        # 重复缩放比例以匹配每个接触点 (n_objects, batch_size_each*n_contact)
        scale = self.object_scale_tensor.repeat_interleave(n_points, dim=1)
        
        # 将接触点转换到物体本地坐标系（除以缩放比例）
        x = x / scale.unsqueeze(2)
        
        # 遍历每个物体计算SDF
        for i in range(len(self.object_mesh_list)):
            face_verts = self.object_face_verts_list[i]
            
            # 计算SDF：距离平方、距离符号和法向量
            dis, dis_signs, normal, _ = compute_sdf(x[i], face_verts)
            
            # 如果需要最近点，计算投影点：x - 距离 * 法向量
            if with_closest_points:
                closest_points.append(x[i] - dis.sqrt().unsqueeze(1) * normal)
            
            # 计算实际距离（带数值稳定性保护）
            dis = torch.sqrt(dis + 1e-8)
            
            # 应用符号：注意这里是内部为正，外部为负（与常规相反）
            dis = dis * (-dis_signs)
            distance.append(dis)
            
            # 法向量也相应翻转方向
            normals.append(normal * dis_signs.unsqueeze(1))
        
        # 堆叠所有物体的结果
        distance = torch.stack(distance)
        normals = torch.stack(normals)
        
        # 将距离转换回世界坐标系（乘以缩放比例）
        distance = distance * scale
        
        # 重塑回原始批量格式
        distance = distance.reshape(-1, n_points)
        normals = normals.reshape(-1, n_points, 3)
        
        # 如果需要最近点，处理并返回
        if with_closest_points:
            closest_points = (torch.stack(closest_points) * scale.unsqueeze(2)).reshape(-1, n_points, 3)
            return distance, normals, closest_points
        
        return distance, normals

    def get_plotly_data(self, i, color='lightgreen', opacity=0.5, pose=None):
        """
        获取用于plotly.graph_objects可视化的网格数据
        
        支持应用姿态变换和缩放
        
        Parameters
        ----------
        i: int
            数据索引（在总批量中的位置）
        color: str
            网格颜色（plotly支持的颜色字符串）
        opacity: float
            不透明度（0-1之间）
        pose: (4, 4) numpy.ndarray
            齐次变换矩阵（可选），将网格从本地坐标系转换到世界坐标系
        
        Returns
        -------
        data: list
            plotly.graph_objects.Mesh3d对象列表，可直接用于Figure
        """
        # 计算物体索引和实例索引
        model_index = i // self.batch_size_each
        model_scale = self.object_scale_tensor[model_index, i % self.batch_size_each].detach().cpu().numpy()
        
        # 获取网格并应用缩放
        mesh = self.object_mesh_list[model_index]
        vertices = mesh.vertices * model_scale
        
        # 如果提供姿态变换，应用旋转和平移
        if pose is not None:
            pose = np.array(pose, dtype=np.float32)
            vertices = vertices @ pose[:3, :3].T + pose[:3, 3]
        
        # 创建Plotly 3D网格对象
        data = go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1], 
            z=vertices[:, 2], 
            i=mesh.faces[:, 0], 
            j=mesh.faces[:, 1], 
            k=mesh.faces[:, 2], 
            color=color, 
            opacity=opacity
        )
        return [data]