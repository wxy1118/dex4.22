"""
Last modified date: 2023.02.23
Author: Jialiang Zhang
Description: 模拟退火优化器类
             结合RMSProp梯度下降和随机重采样，用于抓取姿态优化
"""

import torch


class Annealing:
    def __init__(self, hand_model, switch_possibility=0.5, starting_temperature=18, temperature_decay=0.95, annealing_period=30,
                 step_size=0.005, stepsize_period=50, mu=0.98, device='cpu'):
        """
        创建模拟退火优化器
        
        优化策略：
        - 接触点索引：使用随机重采样更新
        - 平移、旋转、关节角：使用带步长衰减的RMSProp更新
        - 参数更新：使用模拟退火机制接受/拒绝
        
        Parameters
        ----------
        hand_model: hand_model.HandModel
            手部模型实例
        switch_possibility: float
            每步重采样每个接触点索引的概率
        starting_temperature: float
            初始退火温度（控制接受次优解的概率）
        temperature_decay: float
            温度衰减率（每周期乘以该因子）
        annealing_period: int
            温度衰减周期（多少步衰减一次）
        step_size: float
            初始步长
        stepsize_period: int
            步长衰减周期
        mu: float
            RMSProp的动量系数（1 - 衰减率）
        device: str
            计算设备
        """

        self.hand_model = hand_model
        self.device = device
        self.switch_possibility = switch_possibility
        self.starting_temperature = torch.tensor(starting_temperature, dtype=torch.float, device=device)
        self.temperature_decay = torch.tensor(temperature_decay, dtype=torch.float, device=device)
        self.annealing_period = torch.tensor(annealing_period, dtype=torch.long, device=device)
        self.step_size = torch.tensor(step_size, dtype=torch.float, device=device)
        self.step_size_period = torch.tensor(stepsize_period, dtype=torch.long, device=device)
        self.mu = torch.tensor(mu, dtype=torch.float, device=device)
        self.step = 0  # 优化步数计数器

        # 用于存储上一步的参数状态（以便在拒绝更新时恢复）
        self.old_hand_pose = None
        self.old_contact_point_indices = None
        self.old_global_transformation = None
        self.old_global_rotation = None
        self.old_current_status = None
        self.old_contact_points = None
        self.old_grad_hand_pose = None
        
        # RMSProp的指数移动平均梯度平方（用于自适应步长）
        self.ema_grad_hand_pose = torch.zeros(self.hand_model.n_dofs + 9, dtype=torch.float, device=device)

    def try_step(self):
        """
        尝试更新平移、旋转、关节角度和接触点索引
        
        更新策略：
        1. 计算当前步长（随时间衰减）
        2. 计算RMSProp自适应梯度缩放
        3. 更新连续参数（hand_pose）
        4. 随机重采样部分接触点索引
        5. 保存旧状态并应用新参数
        
        Returns
        -------
        s: torch.Tensor
            当前步长值
        """

        # 计算当前步长：指数衰减 schedule
        s = self.step_size * self.temperature_decay ** torch.div(self.step, self.step_size_period, rounding_mode='floor')
        step_size = torch.zeros(*self.hand_model.hand_pose.shape, dtype=torch.float, device=self.device) + s

        # 更新EMA梯度平方（RMSProp风格）
        self.ema_grad_hand_pose = self.mu * (self.hand_model.hand_pose.grad ** 2).mean(0) + \
            (1 - self.mu) * self.ema_grad_hand_pose

        # 更新手部姿态参数（梯度下降步）
        hand_pose = self.hand_model.hand_pose - \
            step_size * self.hand_model.hand_pose.grad / (torch.sqrt(self.ema_grad_hand_pose) + 1e-6)
        
        # 生成接触点索引的随机切换掩码
        batch_size, n_contact = self.hand_model.contact_point_indices.shape
        switch_mask = torch.rand(batch_size, n_contact, dtype=torch.float, device=self.device) < self.switch_possibility
        
        # 随机重采样被标记的接触点索引
        contact_point_indices = self.hand_model.contact_point_indices.clone()
        contact_point_indices[switch_mask] = torch.randint(self.hand_model.n_contact_candidates, size=[switch_mask.sum()], device=self.device)

        # 保存当前状态（用于可能的回滚）
        self.old_hand_pose = self.hand_model.hand_pose
        self.old_contact_point_indices = self.hand_model.contact_point_indices
        self.old_global_transformation = self.hand_model.global_translation
        self.old_global_rotation = self.hand_model.global_rotation
        self.old_current_status = self.hand_model.current_status
        self.old_contact_points = self.hand_model.contact_points
        self.old_grad_hand_pose = self.hand_model.hand_pose.grad
        
        # 应用新参数
        self.hand_model.set_parameters(hand_pose, contact_point_indices)

        self.step += 1  # 步数计数器递增

        return s

    def accept_step(self, energy, new_energy):
        """
        使用模拟退火机制接受或拒绝参数更新
        
        决策规则：
        - 如果new_energy < energy：总是接受
        - 否则：以概率exp((energy - new_energy)/temperature)接受
        
        对拒绝的批次恢复旧参数
        
        Parameters
        ----------
        energy: (N,) torch.Tensor
            更新前的能量
        new_energy: (N,) torch.Tensor
            更新后的能量
            
        Returns
        -------
        accept: (N,) torch.BoolTensor
            每个批次是否接受更新
        temperature: torch.Tensor
            当前退火温度
        """

        batch_size = energy.shape[0]
        
        # 计算当前温度（随时间衰减）
        temperature = self.starting_temperature * self.temperature_decay ** torch.div(self.step, self.annealing_period, rounding_mode='floor')

        # 生成随机数用于接受决策
        alpha = torch.rand(batch_size, dtype=torch.float, device=self.device)
        
        # 模拟退火接受准则：以一定概率接受次优解
        accept = alpha < torch.exp((energy - new_energy) / temperature)

        # 对拒绝的批次恢复旧参数
        with torch.no_grad():
            reject = ~accept
            self.hand_model.hand_pose[reject] = self.old_hand_pose[reject]
            self.hand_model.contact_point_indices[reject] = self.old_contact_point_indices[reject]
            self.hand_model.global_translation[reject] = self.old_global_transformation[reject]
            self.hand_model.global_rotation[reject] = self.old_global_rotation[reject]
            
            # 重新计算运动学状态（因为current_status无法直接索引）
            self.hand_model.current_status = self.hand_model.chain.forward_kinematics(self.hand_model.hand_pose[:, 9:])
            self.hand_model.contact_points[reject] = self.old_contact_points[reject]
            self.hand_model.hand_pose.grad[reject] = self.old_grad_hand_pose[reject]

        return accept, temperature

    def zero_grad(self):
        """
        清空平移、旋转和关节角度的梯度
        """
        if self.hand_model.hand_pose.grad is not None:
            self.hand_model.hand_pose.grad.data.zero_()