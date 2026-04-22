"""
Last modified date: 2023.02.23
Author: Jialiang Zhang, Ruicheng Wang
Description: Class HandModel
"""


import os
import json
import numpy as np
import torch
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d
import pytorch_kinematics as pk
import plotly.graph_objects as go
import pytorch3d.structures
import pytorch3d.ops
import trimesh as tm
from torchsdf import index_vertices_by_faces, compute_sdf


class HandModel:
    """
    一个用于表示和操作MJCF格式机器人手部模型的类。
    该类支持：
    - 加载 MJCF 文件，构建运动链
    - 加载网格文件，构建可视化与碰撞模型
    - 加载预定义的接触点与穿透检测点
    - 计算正向运动学、表面点采样、接触点变换
    - 计算手部与外部物体的SDF距离、自穿透能量
    - 提供可视化接口（Plotly）
    """

    def __init__(self, mjcf_path, mesh_path, contact_points_path, penetration_points_path, n_surface_points=0, device='cpu'):
        """
        创建手部模型实例。
        
        Parameters
        ----------
        mjcf_path: str
            MJCF文件路径，描述机器人运动学结构
        mesh_path: str
            网格文件目录，存放各link的.obj文件
        contact_points_path: str
            JSON文件路径，存放手工标注的候选接触点（局部坐标）
        penetration_points_path: str
            JSON文件路径，存放手工标注的自穿透检测关键点（局部坐标）
        n_surface_points: int
            从手表面均匀采样的点数，采用farthest point sampling
        device: str | torch.device
            张量所在设备
        """

        self.device = device
        
        # 1. 根据MJCF文件构建pytorch_kinematics运动链
        self.chain = pk.build_chain_from_mjcf(open(mjcf_path).read()).to(dtype=torch.float, device=device)
        self.n_dofs = len(self.chain.get_joint_parameter_names())   # 自由度数量
        
        # 2. 加载接触点与穿透检测点
        contact_points = json.load(open(contact_points_path, 'r')) if contact_points_path is not None else None
        penetration_points = json.load(open(penetration_points_path, 'r')) if penetration_points_path is not None else None

        # 3. 递归地构建每个link的网格数据
        self.mesh = {}          # 每个link对应的顶点、面、候选点、穿透点等
        areas = {}              # 用于按面积比例采样表面点

        def build_mesh_recurse(body):
            """
            递归遍历运动链，为每个visual link加载/生成网格
            """
            if len(body.link.visuals) > 0:
                link_name = body.link.name
                print(f"Processing link: {link_name}")  # 添加这行来查看实际的链接名称
                link_vertices = []      # 合并该link下所有visual几何的顶点
                link_faces = []
                n_link_vertices = 0
                for visual in body.link.visuals:
                    # 处理缩放
                    scale = torch.tensor([1, 1, 1], dtype=torch.float, device=device)
                    if visual.geom_type == "box":
                        # 加载单位立方体并按geom_param缩放
                        link_mesh = tm.load_mesh(os.path.join(mesh_path, 'box.obj'), process=False)
                        link_mesh.vertices *= visual.geom_param.detach().cpu().numpy()
                    elif visual.geom_type == "capsule":
                        # 创建胶囊 primitive
                        r, h = visual.geom_param[0], visual.geom_param[1]
                        link_mesh = tm.primitives.Capsule(radius=r, height=h*2).apply_translation((0, 0, -h))
                    # elif visual.geom_type == "mesh":
                    #     # 加载外部obj文件
                    #     fname = visual.geom_param[0].split(":")[1] + ".obj"
                    #     link_mesh = tm.load_mesh(os.path.join(mesh_path, fname), process=False)
                    elif visual.geom_type == "mesh":
                        mesh_filename = visual.geom_param[0].split(":")[1] if ":" in visual.geom_param[0] else visual.geom_param[0]
                        # 尝试加载.obj，如果不存在则加载.stl
                        obj_path = os.path.join(mesh_path, mesh_filename + ".obj")
                        stl_path = os.path.join(mesh_path, mesh_filename + ".STL")
                        if os.path.exists(obj_path):
                            link_mesh = tm.load_mesh(obj_path, process=False)
                        elif os.path.exists(stl_path):
                            link_mesh = tm.load_mesh(stl_path, process=False)
                        else:
                            raise FileNotFoundError(f"Mesh file not found: {obj_path} or {stl_path}")
                        if visual.geom_param[1] is not None:
                            scale = torch.tensor(visual.geom_param[1], dtype=torch.float, device=device)
                    # 将顶点变换到link坐标系
                    vertices = torch.tensor(link_mesh.vertices, dtype=torch.float, device=device)
                    faces  = torch.tensor(link_mesh.faces,    dtype=torch.long, device=device)
                    pos = visual.offset.to(self.device)
                    vertices = vertices * scale
                    vertices = pos.transform_points(vertices)
                    link_vertices.append(vertices)
                    link_faces.append(faces + n_link_vertices)
                    n_link_vertices += len(vertices)
                # 合并该link所有visual几何
                link_vertices = torch.cat(link_vertices, dim=0)
                link_faces    = torch.cat(link_faces,    dim=0)
                
                # 加载该link的候选接触点/穿透点
                contact_candidates = torch.tensor(contact_points[link_name], dtype=torch.float32, device=device).reshape(-1, 3) if contact_points is not None else None
                penetration_keypoints = torch.tensor(penetration_points[link_name], dtype=torch.float32, device=device).reshape(-1, 3) if penetration_points is not None else None
                self.mesh[link_name] = {
                    'vertices': link_vertices,
                    'faces': link_faces,
                    'contact_candidates': contact_candidates,
                    'penetration_keypoints': penetration_keypoints,
                }
                # 为部分link缓存face_verts，供后续SDF计算
                if link_name in ['robot0:palm', 'robot0:palm_child', 'robot0:lfmetacarpal_child']:
                    link_face_verts = index_vertices_by_faces(link_vertices, link_faces)
                    self.mesh[link_name]['face_verts'] = link_face_verts
                else:
                    # 其余link用参数化几何（胶囊）计算SDF
                    self.mesh[link_name]['geom_param'] = body.link.visuals[0].geom_param
                # 记录面积，用于按比例采样表面点
                areas[link_name] = tm.Trimesh(link_vertices.cpu().numpy(), link_faces.cpu().numpy()).area.item()
            # 递归子link
            for children in body.children:
                build_mesh_recurse(children)
        build_mesh_recurse(self.chain._root)

        # 4. 提取关节限位
        self.joints_names = []
        self.joints_lower = []
        self.joints_upper = []

        def set_joint_range_recurse(body):
            if body.joint.joint_type != "fixed":
                self.joints_names.append(body.joint.name)
                self.joints_lower.append(body.joint.range[0])
                self.joints_upper.append(body.joint.range[1])
                # debug
                print(f"Joint: {body.joint.name}, type: {body.joint.joint_type}, range: {body.joint.range}")
            else:
                print(f"Fixed joint: {body.joint.name}, type: {body.joint.joint_type}")
            for children in body.children:
                set_joint_range_recurse(children)
        set_joint_range_recurse(self.chain._root)
        self.joints_lower = torch.stack(self.joints_lower).float().to(device)
        self.joints_upper = torch.stack(self.joints_upper).float().to(device)

        # 5. 按面积比例在每个link表面采样点（FPS）
        total_area = sum(areas.values())
        num_samples = {link_name: int(areas[link_name] / total_area * n_surface_points) for link_name in self.mesh}
        # 把因四舍五入少掉的点补给第一个link
        num_samples[list(num_samples.keys())[0]] += n_surface_points - sum(num_samples.values())
        for link_name in self.mesh:
            if num_samples[link_name] == 0:
                self.mesh[link_name]['surface_points'] = torch.tensor([], dtype=torch.float, device=device).reshape(0, 3)
                continue
            mesh = pytorch3d.structures.Meshes(
                self.mesh[link_name]['vertices'].unsqueeze(0),
                self.mesh[link_name]['faces'].unsqueeze(0)
            )
            # 先密集采样，再用farthest sampling
            dense_point_cloud = pytorch3d.ops.sample_points_from_meshes(mesh, num_samples=100 * num_samples[link_name])
            surface_points = pytorch3d.ops.sample_farthest_points(dense_point_cloud, K=num_samples[link_name])[0][0]
            surface_points = surface_points.to(dtype=torch.float, device=device)
            self.mesh[link_name]['surface_points'] = surface_points

        # 6. 建立全局索引，方便把link局部点拼成一个大张量
        self.link_name_to_link_index = dict(zip([link_name for link_name in self.mesh], range(len(self.mesh))))
        # 接触候选点
        self.contact_candidates = [self.mesh[link_name]['contact_candidates'] for link_name in self.mesh]
        self.global_index_to_link_index = sum([[i] * len(c) for i, c in enumerate(self.contact_candidates)], [])
        self.contact_candidates = torch.cat(self.contact_candidates, dim=0)
        self.global_index_to_link_index = torch.tensor(self.global_index_to_link_index, dtype=torch.long, device=device)
        self.n_contact_candidates = self.contact_candidates.shape[0]
        # 穿透检测点
        self.penetration_keypoints = [self.mesh[link_name]['penetration_keypoints'] for link_name in self.mesh]
        self.global_index_to_link_index_penetration = sum([[i] * len(p) for i, p in enumerate(self.penetration_keypoints)], [])
        self.penetration_keypoints = torch.cat(self.penetration_keypoints, dim=0)
        self.global_index_to_link_index_penetration = torch.tensor(self.global_index_to_link_index_penetration, dtype=torch.long, device=device)
        self.n_keypoints = self.penetration_keypoints.shape[0]

        # 7. 缓存运行时变量
        self.hand_pose = None
        self.contact_point_indices = None
        self.global_translation = None
        self.global_rotation = None
        self.current_status = None
        self.contact_points = None

    # ------------------------------------------------------------------
    # ----------------------  运行时设置参数  ----------------------------
    # ------------------------------------------------------------------
    def set_parameters(self, hand_pose, contact_point_indices=None):
        """
        设置手部位姿（全局平移+旋转+关节角）以及可选的接触点索引。
        
        Parameters
        ----------
        hand_pose: (B, 3+6+n_dofs)  torch.Tensor
            3平移 + 6D旋转 + 关节角
        contact_point_indices: (B, n_contact) 可选
            从候选点里挑哪些作为实际接触点
        """
        self.hand_pose = hand_pose
        if self.hand_pose.requires_grad:
            self.hand_pose.retain_grad()
        self.global_translation = self.hand_pose[:, 0:3]
        self.global_rotation = robust_compute_rotation_matrix_from_ortho6d(self.hand_pose[:, 3:9])
        # 正向运动学
        self.current_status = self.chain.forward_kinematics(self.hand_pose[:, 9:])
        if contact_point_indices is not None:
            self.contact_point_indices = contact_point_indices
            batch_size, n_contact = contact_point_indices.shape
            # 取出局部坐标下的接触点
            self.contact_points = self.contact_candidates[self.contact_point_indices]
            link_indices = self.global_index_to_link_index[self.contact_point_indices]
            # 把局部点变换到世界坐标
            transforms = torch.zeros(batch_size, n_contact, 4, 4, dtype=torch.float, device=self.device)
            for link_name in self.mesh:
                mask = link_indices == self.link_name_to_link_index[link_name]
                cur = self.current_status[link_name].get_matrix().unsqueeze(1).expand(batch_size, n_contact, 4, 4)
                transforms[mask] = cur[mask]
            self.contact_points = torch.cat([self.contact_points, torch.ones(batch_size, n_contact, 1, dtype=torch.float, device=self.device)], dim=2)
            self.contact_points = (transforms @ self.contact_points.unsqueeze(3))[:, :, :3, 0]
            self.contact_points = self.contact_points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)

    # ------------------------------------------------------------------
    # ----------------------  距离/穿透计算  ----------------------------
    # ------------------------------------------------------------------
    def cal_distance(self, x):
        """
        计算外部点云到手部表面的**带符号距离**（内部>0，外部<0）。
        对胶囊采用解析SDF，对一般网格采用改进版Kaolin计算SDF。
        
        Parameters
        ----------
        x: (B, N, 3)  外部点云（世界坐标）
        
        Returns
        -------
        dis: (B, N)   每个点到手的（最大）带符号距离
        """
        dis = []
        # 先转到手根坐标系
        x = (x - self.global_translation.unsqueeze(1)) @ self.global_rotation
        for link_name in self.mesh:
            # 跳过一些不贡献碰撞的link
            if link_name in ['robot0:forearm', 'robot0:wrist_child', 'robot0:ffknuckle_child', 
                             'robot0:mfknuckle_child', 'robot0:rfknuckle_child', 'robot0:lfknuckle_child',
                             'robot0:thbase_child', 'robot0:thhub_child']:
                continue
            matrix = self.current_status[link_name].get_matrix()
            x_local = (x - matrix[:, :3, 3].unsqueeze(1)) @ matrix[:, :3, :3]
            x_local = x_local.reshape(-1, 3)
            if 'geom_param' not in self.mesh[link_name]:
                # 通用网格 => 用Kaolin SDF
                face_verts = self.mesh[link_name]['face_verts']
                dis_local, dis_signs, _, _ = compute_sdf(x_local, face_verts)
                dis_local = torch.sqrt(dis_local + 1e-8)
                dis_local = dis_local * (-dis_signs)   # 内部为正
            else:
                # 胶囊 => 解析SDF
                height = self.mesh[link_name]['geom_param'][1] * 2
                radius = self.mesh[link_name]['geom_param'][0]
                nearest_point = x_local.detach().clone()
                nearest_point[:, :2] = 0
                nearest_point[:, 2] = torch.clamp(nearest_point[:, 2], 0, height)
                dis_local = radius - (x_local - nearest_point).norm(dim=1)
            dis.append(dis_local.reshape(x.shape[0], x.shape[1]))
        # 取各link距离的最大值（即手整体距离）
        dis = torch.max(torch.stack(dis, dim=0), dim=0)[0]
        return dis

    def self_penetration(self):
        """
        计算自穿透能量：把穿透检测点两两比较，距离<2cm则产生惩罚。
        
        Returns
        -------
        E_spen: (B,)  每批数据的自穿透能量
        """
        batch_size = self.global_translation.shape[0]
        points = self.penetration_keypoints.clone().repeat(batch_size, 1, 1)
        link_indices = self.global_index_to_link_index_penetration.clone().repeat(batch_size, 1)
        # 变换到世界坐标
        transforms = torch.zeros(batch_size, self.n_keypoints, 4, 4, dtype=torch.float, device=self.device)
        for link_name in self.mesh:
            mask = link_indices == self.link_name_to_link_index[link_name]
            cur = self.current_status[link_name].get_matrix().unsqueeze(1).expand(batch_size, self.n_keypoints, 4, 4)
            transforms[mask] = cur[mask]
        points = torch.cat([points, torch.ones(batch_size, self.n_keypoints, 1, dtype=torch.float, device=self.device)], dim=2)
        points = (transforms @ points.unsqueeze(3))[:, :, :3, 0]
        points = points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        # 两两距离
        dis = (points.unsqueeze(1) - points.unsqueeze(2) + 1e-13).square().sum(3).sqrt()
        dis = torch.where(dis < 1e-6, 1e6 * torch.ones_like(dis), dis)  # 去掉自身距离
        dis = 0.02 - dis
        E_spen = torch.where(dis > 0, dis, torch.zeros_like(dis))
        return E_spen.sum((1, 2))

    # ------------------------------------------------------------------
    # ----------------------  获取各类点云  ----------------------------
    # ------------------------------------------------------------------
    def get_surface_points(self):
        """
        返回世界坐标下的表面采样点
        """
        points = []
        batch_size = self.global_translation.shape[0]
        for link_name in self.mesh:
            n = self.mesh[link_name]['surface_points'].shape[0]
            pts = self.current_status[link_name].transform_points(self.mesh[link_name]['surface_points'])
            if 1 < batch_size != pts.shape[0]:
                pts = pts.expand(batch_size, n, 3)
            points.append(pts)
        points = torch.cat(points, dim=-2).to(self.device)
        points = points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        return points

    def get_contact_candidates(self):
        """
        返回世界坐标下的所有候选接触点
        """
        points = []
        batch_size = self.global_translation.shape[0]
        for link_name in self.mesh:
            n = self.mesh[link_name]['contact_candidates'].shape[0]
            pts = self.current_status[link_name].transform_points(self.mesh[link_name]['contact_candidates'])
            if 1 < batch_size != pts.shape[0]:
                pts = pts.expand(batch_size, n, 3)
            points.append(pts)
        points = torch.cat(points, dim=-2).to(self.device)
        points = points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        return points

    def get_penetraion_keypoints(self):
        """
        返回世界坐标下的穿透检测关键点
        """
        points = []
        batch_size = self.global_translation.shape[0]
        for link_name in self.mesh:
            n = self.mesh[link_name]['penetration_keypoints'].shape[0]
            pts = self.current_status[link_name].transform_points(self.mesh[link_name]['penetration_keypoints'])
            if 1 < batch_size != pts.shape[0]:
                pts = pts.expand(batch_size, n, 3)
            points.append(pts)
        points = torch.cat(points, dim=-2).to(self.device)
        points = points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        return points

    # ------------------------------------------------------------------
    # ----------------------  可视化接口  -------------------------------
    # ------------------------------------------------------------------
    def get_plotly_data(self, i, opacity=0.5, color='lightblue', with_contact_points=False, pose=None):
        """
        生成plotly.graph_objects可视化数据（三角网格+可选接触点）
        
        Parameters
        ----------
        i: int                         批次中第i个样本
        opacity: float                 网格透明度
        color: str                     网格颜色
        with_contact_points: bool      是否同时画出接触点
        pose: (4,4) np.ndarray        额外变换（例如将手放在桌面）
        
        Returns
        -------
        data: list[go.Mesh3d, go.Scatter3d]  可直接传入plotly.Figure
        """
        if pose is not None:
            pose = np.array(pose, dtype=np.float32)
        data = []
        for link_name in self.mesh:
            v = self.current_status[link_name].transform_points(self.mesh[link_name]['vertices'])
            if len(v.shape) == 3:
                v = v[i]
            v = v @ self.global_rotation[i].T + self.global_translation[i]
            v = v.detach().cpu()
            f = self.mesh[link_name]['faces'].detach().cpu()
            if pose is not None:
                v = v @ pose[:3, :3].T + pose[:3, 3]
            data.append(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2],
                                  i=f[:, 0], j=f[:, 1], k=f[:, 2],
                                  color=color, opacity=opacity))
        if with_contact_points and self.contact_points is not None:
            cp = self.contact_points[i].detach().cpu()
            if pose is not None:
                cp = cp @ pose[:3, :3].T + pose[:3, 3]
            data.append(go.Scatter3d(x=cp[:, 0], y=cp[:, 1], z=cp[:, 2],
                                     mode='markers', marker=dict(color='red', size=5)))
        return data