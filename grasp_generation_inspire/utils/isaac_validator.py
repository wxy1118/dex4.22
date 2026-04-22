"""
Last modified date: 2026.02.04
Author: Ruicheng Wang -> Modified by Assistant
Description: Class IsaacValidator (Fixed for Inspire Hand & GUI Crash)
"""

from isaacgym import gymapi
from isaacgym import gymutil
import math
from time import sleep

gym = gymapi.acquire_gym()


class IsaacValidator():

    def __init__(self,
                 mode='direct',
                 hand_friction=10,  #3
                 obj_friction=3.,
                 threshold_dis=0.1,
                 env_batch=1,
                 sim_step=100,
                 gpu=0,
                 debug_interval=0.05):

        self.hand_friction = hand_friction
        self.obj_friction = obj_friction
        self.debug_interval = debug_interval
        self.threshold_dis = threshold_dis
        self.env_batch = env_batch
        self.gpu = gpu
        self.sim_step = sim_step
        self.envs = []
        self.hand_handles = []
        self.obj_handles = []
        self.hand_rigid_body_sets = []
        self.obj_rigid_body_sets = []
        
        # --- 修复 1: 适配 Inspire Hand 的 12 个关节名称 ---
        self.joint_names = [
            'R_thumb_MCP_joint1', 'R_thumb_MCP_joint2', 'R_thumb_PIP_joint', 'R_thumb_DIP_joint',
            'R_index_MCP_joint', 'R_index_DIP_joint',
            'R_middle_MCP_joint', 'R_middle_DIP_joint',
            'R_ring_MCP_joint', 'R_ring_DIP_joint',
            'R_pinky_MCP_joint', 'R_pinky_DIP_joint'
        ]
        
        self.hand_asset = None
        self.obj_asset = None

        self.sim_params = gymapi.SimParams()

        # set common parameters
        self.sim_params.dt = 1/60         
        self.sim_params.substeps = 2                   
        self.sim_params.gravity = gymapi.Vec3(0.0, -9.8, 0)

        # set PhysX-specific parameters
        self.sim_params.physx.use_gpu = True
        self.sim_params.physx.solver_type = 1                   
        self.sim_params.physx.num_position_iterations = 20     # 原8, 该参数对有效率影响较大
        self.sim_params.physx.num_velocity_iterations = 2       # 原0，该参数对有效率影响较大 
        self.sim_params.physx.contact_offset = 0.005             # 原0.01，cyk第一次修改为0.005
        self.sim_params.physx.rest_offset = 0.0001                 # 原0.0，cyk第一次修改为0.0001
        # ================= [新增修复：扩大物理引擎显存池] =================
        # 防止 PxgAABBManager 报错导致物体直接穿模
        self.sim_params.physx.max_gpu_contact_pairs = 8 * 1024 * 1024 
        self.sim_params.physx.default_buffer_size_multiplier = 10.0  # 将缓冲区扩大10倍
        # ==================================================================
        


        self.sim_params.use_gpu_pipeline = False
        self.sim = gym.create_sim(self.gpu, self.gpu, gymapi.SIM_PHYSX,
                                  self.sim_params)
        self.camera_props = gymapi.CameraProperties()
        self.camera_props.width = 800
        self.camera_props.height = 600
        self.camera_props.use_collision_geometry = True

        # set viewer
        self.viewer = None
        if mode == "gui":
            self.has_viewer = True
            self.viewer = gym.create_viewer(self.sim, self.camera_props)
            # 调整相机视角，方便观察抓取
            gym.viewer_camera_look_at(self.viewer, None, gymapi.Vec3(0.5, 0.5, 0.5),
                                      gymapi.Vec3(0, 0, 0))
        else:
            self.has_viewer = False

        self.hand_asset_options = gymapi.AssetOptions()
        self.hand_asset_options.disable_gravity = True
        self.hand_asset_options.fix_base_link = True
        self.hand_asset_options.collapse_fixed_joints = True

        # ================= [修改外挂1：优化 V-HACD] =================
        self.hand_asset_options.vhacd_enabled = True
        self.hand_asset_options.vhacd_params.resolution = 100000  # 降低一点分辨率，防爆显存
        self.hand_asset_options.vhacd_params.max_convex_hulls = 32 # 限制最多生成32个凸包
        self.hand_asset_options.armature = 0.       

        self.obj_asset_options = gymapi.AssetOptions()
        self.obj_asset_options.override_com = True
        self.obj_asset_options.override_inertia = True
        self.obj_asset_options.density = 30000        # 原500，cyk第一次修改为800

        self.test_rotations = [
            gymapi.Transform(gymapi.Vec3(0, 0, 0), gymapi.Quat(0, 0, 0, 1)),
            gymapi.Transform(
                gymapi.Vec3(0, 0, 0),
                gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 0, 1),
                                            1 * math.pi)),
            gymapi.Transform(
                gymapi.Vec3(0, 0, 0),
                gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 0, 1),
                                            0.5 * math.pi)),
            gymapi.Transform(
                gymapi.Vec3(0, 0, 0),
                gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 0, 1),
                                            -0.5 * math.pi)),
            gymapi.Transform(
                gymapi.Vec3(0, 0, 0),
                gymapi.Quat.from_axis_angle(gymapi.Vec3(1, 0, 0),
                                            0.5 * math.pi)),
            gymapi.Transform(
                gymapi.Vec3(0, 0, 0),
                gymapi.Quat.from_axis_angle(gymapi.Vec3(1, 0, 0),
                                            -0.5 * math.pi)),
        ]
        # self.test_rotations = [
        #     gymapi.Transform(gymapi.Vec3(0, 0, 0), gymapi.Quat(0, 0, 0, 1)),
        #     # 简化旋转测试，只测试主要方向，防止晃瞎眼
        #     gymapi.Transform(gymapi.Vec3(0, 0, 0), gymapi.Quat(0, 0, 0, 1)),
        # ]

    def set_asset(self, hand_root, hand_file, obj_root, obj_file):
        self.hand_asset = gym.load_asset(self.sim, hand_root, hand_file,
                                         self.hand_asset_options)
        self.obj_asset = gym.load_asset(self.sim, obj_root, obj_file,
                                        self.obj_asset_options)

    def add_env(self, hand_rotation, hand_translation, hand_qpos, obj_scale, target_qpos=None):
        # 这里的代码基本不变，但为了确保 Inspire Hand 正常，建议把 stiffness 调大一点
        for test_rot in self.test_rotations:
            env = gym.create_env(self.sim, gymapi.Vec3(-1, -1, -1),
                                 gymapi.Vec3(1, 1, 1), 6)
            self.envs.append(env)
            pose = gymapi.Transform()
            pose.r = gymapi.Quat(*hand_rotation[1:], hand_rotation[0])
            pose.p = gymapi.Vec3(*hand_translation)
            pose = test_rot * pose
            
            # 使用 "inspire_hand" 作为 actor name
            hand_actor_handle = gym.create_actor(
                env, self.hand_asset, pose, "inspire_hand", 0, -1)
            self.hand_handles.append(hand_actor_handle)
            
            hand_props = gym.get_actor_dof_properties(env, hand_actor_handle)
            hand_props["driveMode"].fill(gymapi.DOF_MODE_POS)
            # Inspire 手可能需要更硬的控制参数  
            hand_props["stiffness"].fill(5000.0)     #400.0
            hand_props["damping"].fill(5.0)        #40.0

            # ================= [新增外挂 2] =================
            # 强行给原本只有几克的关节注入 0.01 的稳定惯量
            hand_props["armature"].fill(0.01) 
            # ===============================================

            gym.set_actor_dof_properties(env, hand_actor_handle, hand_props)

            # ================= [新增调试代码] 开始 =================
            # 这里的目的是只打印一次（因为有500个环境，不加判断会刷屏）
            if len(self.envs) == 1: 
                print("\n" + "="*30 + " INSPIRE HAND JOINT DEBUG " + "="*30)
                
                # 1. 打印检测到的关节总数
                num_dofs = len(hand_props)
                print(f"[检查] Isaac Gym 检测到的关节数量: {num_dofs}")
                
                # 2. 获取关节名称列表 (从 asset 中读取)
                dof_names = gym.get_asset_dof_names(self.hand_asset)
                
                # 3. 逐个打印每个关节的 刚度(Stiffness) 和 阻尼(Damping)
                print(f"{'关节名称':<30} | {'刚度 (Stiffness)':<15} | {'阻尼 (Damping)':<15} | {'驱动模式'}")
                print("-" * 80)
                
                for i in range(num_dofs):
                    name = dof_names[i]
                    stiff = hand_props['stiffness'][i]
                    damp = hand_props['damping'][i]
                    mode = hand_props['driveMode'][i] # 1=POS, 2=VEL, 3=EFFORT
                    
                    print(f"{name:<30} | {stiff:<15.1f} | {damp:<15.1f} | {mode}")
                
                # [关键判断]
                if num_dofs < 12:
                    print("\n❌ 警告：检测到的关节少于 12 个！这意味着 URDF 里某些关节被设为了 fixed 或 mimic，没被物理引擎控制。")
                else:
                    print("\n✅ 确认：所有 12 个关节都已加载并施加了 PD 参数。")
                    
                print("="*80 + "\n")
            # ================= [新增调试代码] 结束 =================
            
            dof_states = gym.get_actor_dof_states(env, hand_actor_handle,
                                                  gymapi.STATE_ALL)
            for i, joint in enumerate(self.joint_names):
                joint_idx = gym.find_actor_dof_index(env, hand_actor_handle,
                                                     joint,
                                                     gymapi.DOMAIN_ACTOR)
                # 保护：防止索引越界或找不到关节
                if joint_idx != -1:
                    dof_states["pos"][joint_idx] = hand_qpos[i]
            gym.set_actor_dof_states(env, hand_actor_handle, dof_states,
                                     gymapi.STATE_ALL)
            
            if target_qpos is not None:
                gym.set_actor_dof_position_targets(env, hand_actor_handle, target_qpos)
            else:
                # 默认目标位置就是当前位置（保持姿态）
                gym.set_actor_dof_position_targets(env, hand_actor_handle, dof_states["pos"])

            # 设置摩擦力等属性
            hand_shape_props = gym.get_actor_rigid_shape_properties(env, hand_actor_handle)
            for i in range(len(hand_shape_props)):
                hand_shape_props[i].friction = 15 # self.hand_friction
                hand_shape_props[i].rolling_friction = 0.1
                hand_shape_props[i].torsion_friction = 0.1
                # 新增：恢复系数，减少弹性碰撞
                hand_shape_props[i].restitution = 0.01    # 接近完全非弹性碰撞
                hand_shape_props[i].compliance = 0.0005         # 降低合规性，使手指更“硬”
                hand_shape_props[i].thickness = 0.001        # 新增：给碰撞体增加 1mm 的虚拟厚度缓冲
                
            gym.set_actor_rigid_shape_properties(env, hand_actor_handle, hand_shape_props)
            
            # 记录 rigid body 用于接触检测
            hand_rigid_body_set = set()
            for i in range(gym.get_actor_rigid_body_count(env, hand_actor_handle)):
                hand_rigid_body_set.add(gym.get_actor_rigid_body_index(env, hand_actor_handle, i, gymapi.DOMAIN_ENV))
            self.hand_rigid_body_sets.append(hand_rigid_body_set)

            # --- 添加物体 ---
            pose = gymapi.Transform()
            pose.p = gymapi.Vec3(0, 0, 0)
            pose.r = gymapi.Quat(0, 0, 0, 1)
            pose = test_rot * pose
            obj_actor_handle = gym.create_actor(
                env, self.obj_asset, pose, "obj", 0, 1)
            self.obj_handles.append(obj_actor_handle)
            gym.set_actor_scale(env, obj_actor_handle, obj_scale)
            
            obj_shape_props = gym.get_actor_rigid_shape_properties(env, obj_actor_handle)
            for i in range(len(obj_shape_props)):
                obj_shape_props[i].friction = 5 # self.obj_friction
                obj_shape_props[i].restitution = 0.1      # 轻微弹性，帮助稳定接触
                # 新增：恢复系数，减少弹性碰撞
                obj_shape_props[i].compliance = 0.0005      # 物体也加微顺应
                obj_shape_props[i].thickness = 0.001        # 新增：给碰撞体增加 1mm 的虚拟厚度缓冲
            gym.set_actor_rigid_shape_properties(env, obj_actor_handle, obj_shape_props)

            obj_rigid_body_set = set()
            for i in range(gym.get_actor_rigid_body_count(env, obj_actor_handle)):
                obj_rigid_body_set.add(gym.get_actor_rigid_body_index(env, obj_actor_handle, i, gymapi.DOMAIN_ENV))
            self.obj_rigid_body_sets.append(obj_rigid_body_set)

    def add_env_single(self, hand_rotation, hand_translation, hand_qpos, obj_scale, index=0, target_qpos=None):
        # 复用 add_env 的逻辑，简化代码，这里只添加一个环境
        self.test_rotations = [gymapi.Transform(gymapi.Vec3(0, 0, 0), gymapi.Quat(0, 0, 0, 1))]
        self.add_env(hand_rotation, hand_translation, hand_qpos, obj_scale, target_qpos)

    def run_sim(self):


        # ================= [新增] 初始状态可视化逻辑 =================
        if self.has_viewer:
            print("\n[Visualizer] 正在渲染初始状态，请看窗口...")
            
            # 1. 预热渲染循环 (Render Loop without Physics)
            # 让 viewer 有机会把第一帧画出来，消除黑屏
            for i in range(100): 
                gym.step_graphics(self.sim)
                gym.draw_viewer(self.viewer, self.sim, False)
                gym.poll_viewer_events(self.viewer)
                # 稍微睡一下，避免预热太快瞬间结束
                sleep(0.1) 
            
            print("✅ 初始画面已就绪！")
            print("👉 请在终端按 [回车键 (Enter)] 开始物理仿真 (掉落测试)...")
            input() # 程序暂停，直到您按回车
            print("🚀 仿真开始！")
        # ===========================================================


        for _ in range(self.sim_step):
            gym.simulate(self.sim)
            if self.has_viewer:
                sleep(self.debug_interval)
                if gym.query_viewer_has_closed(self.viewer):
                    break
                gym.step_graphics(self.sim)
                gym.draw_viewer(self.viewer, self.sim, False)
                # 强制刷新一下事件，防止窗口卡死
                gym.poll_viewer_events(self.viewer)

        # 检查接触
        success = []
        for i, env in enumerate(self.envs):
            contacts = gym.get_env_rigid_contacts(env)
            flag = False
            for contact in contacts:
                # 检查是否手和物体发生了接触
                if (contact[2] in self.hand_rigid_body_sets[i]) and (contact[3] in self.obj_rigid_body_sets[i]):
                    flag = True
                    break
                if (contact[3] in self.hand_rigid_body_sets[i]) and (contact[2] in self.obj_rigid_body_sets[i]):
                    flag = True
                    break
            success.append(flag)
        return success

    def reset_simulator(self):
        # --- 修复 2: 正确的销毁和重建顺序 ---
        
        # 1. 先销毁旧的 viewer (如果存在)
        if self.has_viewer and self.viewer is not None:
            gym.destroy_viewer(self.viewer) # 参数必须是 viewer，不能是 sim!
            self.viewer = None

        # 2. 销毁旧的 sim
        gym.destroy_sim(self.sim)

        # 3. 创建新的 sim
        self.sim = gym.create_sim(self.gpu, self.gpu, gymapi.SIM_PHYSX, self.sim_params)

        # 4. 如果需要 GUI，基于新的 sim 创建新的 viewer
        if self.has_viewer:
            self.viewer = gym.create_viewer(self.sim, self.camera_props)
            gym.viewer_camera_look_at(self.viewer, None, gymapi.Vec3(0.5, 0.5, 0.5), gymapi.Vec3(0, 0, 0))

        # 5. 清空环境列表
        self.envs = []
        self.hand_handles = []
        self.obj_handles = []
        self.hand_rigid_body_sets = []
        self.obj_rigid_body_sets = []
        # 注意：asset 不需要在这里销毁，因为 gym.destroy_sim 会处理，或者在此处重新 load 也行
        # 这里保留 None，外部循环会重新 set_asset
        self.hand_asset = None
        self.obj_asset = None

    def destroy(self):
        # --- 修复 3: 正确的 destroy 参数 ---
        if self.has_viewer and self.viewer is not None:
            gym.destroy_viewer(self.viewer) # 修复: 传入 self.viewer
        gym.destroy_sim(self.sim)