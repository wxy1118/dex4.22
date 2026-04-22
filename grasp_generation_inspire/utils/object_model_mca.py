import os
import trimesh as tm
import plotly.graph_objects as go
import torch
import pytorch3d.structures
import pytorch3d.ops
import numpy as np

from torchsdf import index_vertices_by_faces, compute_sdf

class ObjectModel:
    def __init__(self, data_root_path, batch_size_each, num_samples=2000, device="cuda"):
        self.device = device
        self.batch_size_each = batch_size_each
        self.data_root_path = data_root_path
        self.num_samples = num_samples

        self.object_code_list = None
        self.object_scale_tensor = None
        self.object_mesh_list = None
        self.object_face_verts_list = None

    

    def initialize(self, object_code_list):
        if not isinstance(object_code_list, list):
            object_code_list = [object_code_list]
        
        self.object_code_list = object_code_list
        self.object_mesh_list = []
        self.object_face_verts_list = []
        self.surface_points_tensor = []
        
        # 修改点：统一设置缩放因子为 0.1
        # 这将使 10cm->M10, 12cm->M12, 16cm->M16, 20cm->M20, 24cm->M24
        #self.object_scale_tensor = torch.full((len(object_code_list), self.batch_size_each), 0.1, device=self.device)
        self.object_scale_tensor = torch.full((len(object_code_list), self.batch_size_each), 1, device=self.device)

        for i, object_code in enumerate(object_code_list):
            # 加载网格 (路径需指向你 normalize_mca.py 处理后的结果)
            mesh_path = os.path.join(self.data_root_path, object_code, "coacd", "decomposed.obj")
            self.object_mesh_list.append(tm.load(mesh_path, force="mesh", process=False))
            
            # 预处理 SDF 计算所需的顶点面片数据
            object_verts = torch.Tensor(self.object_mesh_list[-1].vertices).to(self.device)
            object_faces = torch.Tensor(self.object_mesh_list[-1].faces).long().to(self.device)
            self.object_face_verts_list.append(index_vertices_by_faces(object_verts, object_faces))
            
            # 采样表面点用于穿透检测
            if self.num_samples != 0:
                vertices = torch.tensor(self.object_mesh_list[-1].vertices, dtype=torch.float, device=self.device)
                faces = torch.tensor(self.object_mesh_list[-1].faces, dtype=torch.float, device=self.device)
                mesh = pytorch3d.structures.Meshes(vertices.unsqueeze(0), faces.unsqueeze(0))
                dense_point_cloud = pytorch3d.ops.sample_points_from_meshes(mesh, num_samples=100 * self.num_samples)
                surface_points = pytorch3d.ops.sample_farthest_points(dense_point_cloud, K=self.num_samples)[0][0]
                surface_points.to(dtype=float, device=self.device)
                self.surface_points_tensor.append(surface_points)
        
        if self.num_samples != 0:
            self.surface_points_tensor = torch.stack(self.surface_points_tensor, dim=0).repeat_interleave(self.batch_size_each, dim=0)

        print(f"MCA 物体模型初始化完成：所有模型统一缩放 1 (当前处理物体数: {len(object_code_list)})")

    def cal_distance(self, x, with_closest_points=False):
        _, n_points, _ = x.shape
        x = x.reshape(-1, self.batch_size_each * n_points, 3)
        
        distance = []
        normals = []
        closest_points = []
        
        scale = self.object_scale_tensor.repeat_interleave(n_points, dim=1)
        x = x / scale.unsqueeze(2)
        
        for i in range(len(self.object_mesh_list)):
            face_verts = self.object_face_verts_list[i]
            dis, dis_signs, normal, _ = compute_sdf(x[i], face_verts)
            
            if with_closest_points:
                closest_points.append(x[i] - dis.sqrt().unsqueeze(1) * normal)
            
            dis = torch.sqrt(dis + 1e-8)
            dis = dis * (-dis_signs)
            distance.append(dis)
            normals.append(normal * dis_signs.unsqueeze(1))
        
        distance = torch.stack(distance)
        normals = torch.stack(normals)
        distance = distance * scale
        distance = distance.reshape(-1, n_points)
        normals = normals.reshape(-1, n_points, 3)
        
        if with_closest_points:
            closest_points = (torch.stack(closest_points) * scale.unsqueeze(2)).reshape(-1, n_points, 3)
            return distance, normals, closest_points
        
        return distance, normals

    def get_plotly_data(self, i, color='lightgreen', opacity=0.5, pose=None):
        model_index = i // self.batch_size_each
        model_scale = self.object_scale_tensor[model_index, i % self.batch_size_each].detach().cpu().numpy()
        mesh = self.object_mesh_list[model_index]
        vertices = mesh.vertices * model_scale
        
        if pose is not None:
            pose = np.array(pose, dtype=np.float32)
            vertices = vertices @ pose[:3, :3].T + pose[:3, 3]
        
        data = go.Mesh3d(
            x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2], 
            i=mesh.faces[:, 0], j=mesh.faces[:, 1], k=mesh.faces[:, 2], 
            color=color, opacity=opacity
        )
        return [data]