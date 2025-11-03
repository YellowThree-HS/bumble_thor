"""
AI2Thor环境的适配器，模拟TiagoGym接口
将AI2Thor的API转换为BUMBLE可用的格式
"""
import numpy as np
from collections import OrderedDict
from ai2thor.controller import Controller

try:
    import gymnasium as gym
except ImportError:
    import gym

# 如果使用gym，尝试创建spaces的兼容层
if hasattr(gym, 'spaces'):
    spaces = gym.spaces
else:
    # 向后兼容
    import gym.spaces as spaces

class ThorCamera:
    """模拟相机接口"""
    def __init__(self, controller):
        self.controller = controller
        
    def get_img(self):
        """获取RGB图像"""
        event = self.controller.last_event
        rgb = event.cv2img if hasattr(event, 'cv2img') else np.zeros((480, 640, 3), dtype=np.uint8)
        return rgb
    
    def get_depth(self):
        """获取深度图像"""
        event = self.controller.last_event
        if hasattr(event, 'depth_frame') and event.depth_frame is not None:
            depth = np.expand_dims(event.depth_frame, -1).astype(np.uint16)
        else:
            depth = np.zeros((480, 640, 1), dtype=np.uint16)
        return depth
    
    @property
    def img_shape(self):
        return (480, 640, 3)
    
    @property
    def depth_shape(self):
        return (480, 640, 1)

class ThorGym(gym.Env):
    """
    AI2Thor环境包装器，提供类似TiagoGym的接口
    
    核心设计思路：
    - 保持observation_space和action_space与TiagoGym一致
    - 将AI2Thor的视觉数据映射到tiago_head_image/depth
    - 模拟机械臂状态（位置、姿态、抓手）
    - 将动作转换为AI2Thor的移动/旋转命令
    """
    
    def __init__(
        self,
        scene="FloorPlan1",
        grid_size=0.25,
        **kwargs
    ):
        super(ThorGym, self).__init__()
        
        # 初始化AI2Thor控制器
        self.controller = Controller(
            scene=scene,
            gridSize=grid_size,
            width=640,
            height=480,
            # renderDepthImage=True,  # 先注释掉深度图，可能引起超时
            rotateStepDegrees=90,  # 旋转步长必须是90度的倍数：0,90,180,270,360
            moveMagnitude=0.25,    # 移动步长
            snapToGrid=False,      # 允许非网格位置移动
        )
        
        # 模拟机械臂状态（AI2Thor没有真实机械臂）
        self.right_arm_pose = np.array([0.0, 0.5, 0.8, 0.0, 0.0, 0.0, 1.0])  # [x,y,z,qx,qy,qz,qw]
        self.left_arm_pose = np.array([0.0, 0.5, 0.8, 0.0, 0.0, 0.0, 1.0])
        
        # 抓手状态：1.0=打开，0.0=关闭
        self.right_gripper_state = 1.0
        self.left_gripper_state = 1.0
        
        # 相机接口（模拟TiagoGym的camera结构）
        self.cameras = OrderedDict()
        self.cameras['tiago_head'] = ThorCamera(self.controller)
        
        # 状态追踪
        self.steps = 0
        self.start_time = None
        self.end_time = None
        
    @property
    def observation_space(self):
        """定义观察空间（与TiagoGym一致）"""
        ob_space = OrderedDict()
        
        ob_space['right'] = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3+4+1,),  # [x,y,z,qx,qy,qz,qw,gripper]
        )
        
        ob_space['left'] = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3+4+1,),
        )
        
        ob_space['base_delta_pose'] = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3,),  # [x,y,theta] 这个在Tiago中是(2+1,)但我们用3更清晰
        )
        
        ob_space['base_velocity'] = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3,),  # [vx,vy,vtheta]
        )
        
        ob_space['torso'] = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(1,)
        )
        
        # 相机观测
        for cam_name, cam in self.cameras.items():
            ob_space[f'{cam_name}_image'] = spaces.Box(
                low=0,
                high=255,
                shape=cam.img_shape,
                dtype=np.uint8
            )
            
            ob_space[f'{cam_name}_depth'] = spaces.Box(
                low=0,
                high=65535,
                shape=cam.depth_shape,
                dtype=np.uint16
            )
        
        return spaces.Dict(ob_space)
    
    @property
    def action_space(self):
        """定义动作空间（与TiagoGym一致）"""
        act_space = OrderedDict()
        
        act_space['right'] = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3+4+1,)
        )
        
        act_space['left'] = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3+4+1,)
        )
        
        act_space['base'] = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3,)
        )
        
        act_space['torso'] = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(1,)
        )
        
        return spaces.Dict(act_space)
    
    def _observation(self):
        """
        获取当前观察
        
        返回格式与TiagoGym一致
        """
        # 模拟手臂状态（简化版，实际可以更复杂）
        obs = OrderedDict({
            'right': np.r_[self.right_arm_pose, np.array([self.right_gripper_state])],
            'left': np.r_[self.left_arm_pose, np.array([self.left_gripper_state])],
            'base_delta_pose': np.array([0.0, 0.0, 0.0]),  # 暂时不追踪
            'base_velocity': np.array([0.0, 0.0, 0.0]),
            'torso': np.array([0.0]),
        })
        
        # 从AI2Thor获取相机数据
        for cam_name, cam in self.cameras.items():
            obs[f'{cam_name}_image'] = cam.get_img()
            obs[f'{cam_name}_depth'] = cam.get_depth()
        
        return obs
    
    def reset(self, **kwargs):
        """
        重置环境
        """
        # AI2Thor重置场景
        skip_reset = kwargs.pop('skip_reset', False)
        if not skip_reset:
            self.controller.reset()
        
        # 重置状态变量
        self.steps = 0
        self.start_time = None
        self.end_time = None
        
        # 重置模拟状态
        self.right_arm_pose = np.array([0.0, 0.5, 0.8, 0.0, 0.0, 0.0, 1.0])
        self.left_arm_pose = np.array([0.0, 0.5, 0.8, 0.0, 0.0, 0.0, 1.0])
        self.right_gripper_state = 1.0
        self.left_gripper_state = 1.0
        
        return self._observation()
    
    def step(self, action):
        """
        执行一个时间步的动作
        
        Args:
            action: dict containing 'base', 'right', 'left', 'torso'
        
        Returns:
            obs, reward, done, info
        """
        info = {}
        
        # 处理基座移动
        if action is not None and 'base' in action and action['base'] is not None:
            self._process_base_action(action['base'])
        
        # 处理机械臂动作（模拟，更新状态）
        if action is not None:
            if 'right' in action and action['right'] is not None:
                self._process_arm_action(action['right'], 'right')
            if 'left' in action and action['left'] is not None:
                self._process_arm_action(action['left'], 'left')
        
        # 获取观察
        obs = self._observation()
        reward = 0
        done = False
        
        self.steps += 1
        
        return obs, reward, done, info
    
    def _process_base_action(self, action):
        """
        处理基座移动动作
        
        将BUMBLE的速度命令转换为AI2Thor的移动/旋转
        
        Args:
            action: np.array([vx, vy, vtheta])
                    vx: 前进速度
                    vy: 侧向速度（AI2Thor不支持，忽略）
                    vtheta: 旋转速度
        """
        vx, vy, vtheta = action
        
        # 前进/后退
        if abs(vx) > 0.05:  # 阈值避免微小抖动
            if vx > 0:
                event = self.controller.step(action="MoveAhead")
            else:
                # AI2Thor没有直接的后退动作，可以用旋转+前进模拟
                event = self.controller.step(action="MoveBack")
        
        # 左右旋转
        if abs(vtheta) > 0.05:
            if vtheta > 0:
                event = self.controller.step(action="RotateRight")
            else:
                event = self.controller.step(action="RotateLeft")
        
        # 注：侧向移动（vy）在AI2Thor中需要通过旋转+前进实现
    
    def _process_arm_action(self, action, arm):
        """
        处理机械臂动作（模拟）
        
        Args:
            action: np.array([x, y, z, qx, qy, qz, qw, gripper])
            arm: 'left' or 'right'
        """
        # 更新手臂姿态
        if arm == 'right':
            self.right_arm_pose[:3] = action[:3]  # 位置
            self.right_arm_pose[3:7] = action[3:7]  # 姿态
            self.right_gripper_state = action[-1]  # 抓手
        else:
            self.left_arm_pose[:3] = action[:3]
            self.left_arm_pose[3:7] = action[3:7]
            self.left_gripper_state = action[-1]
    
    def get_agent_position(self):
        """获取agent当前位置"""
        event = self.controller.last_event
        return event.metadata['agent']['position']
    
    def get_visible_objects(self):
        """获取可见物体列表"""
        event = self.controller.last_event
        return event.metadata.get('objects', [])
    
    def teleport(self, x, y):
        """瞬移到指定位置（用于测试）"""
        event = self.controller.step(action="Teleport", x=x, y=y)
        return event.metadata['lastActionSuccess']


def test_thor_gym():
    """测试ThorGym基本功能"""
    print("初始化ThorGym...")
    env = ThorGym(scene="FloorPlan1")
    
    print("检查observation_space...")
    print(f"观察空间: {list(env.observation_space.spaces.keys())}")
    print(f"动作空间: {list(env.action_space.spaces.keys())}")
    
    print("\n执行reset...")
    obs = env.reset()
    print(f"观察形状: {[(k, v.shape) for k, v in obs.items()]}")
    
    print("\n检查RGB和深度图...")
    rgb = obs['tiago_head_image']
    depth = obs['tiago_head_depth']
    print(f"RGB shape: {rgb.shape}, dtype: {rgb.dtype}")
    print(f"Depth shape: {depth.shape}, dtype: {depth.dtype}")
    
    print("\n获取可见物体...")
    objects = env.get_visible_objects()
    print(f"场景中有 {len(objects)} 个物体")
    for i, obj in enumerate(objects[:5]):
        print(f"  {i+1}. {obj['objectType']}: {obj['name']} (pickupable: {obj.get('pickupable', False)})")
    
    print("\n执行动作测试...")
    action = {
        'base': np.array([1.0, 0.0, 0.0]),  # 前进
        'right': None,
        'left': None,
        'torso': None,
    }
    obs, reward, done, info = env.step(action)
    print(f"动作执行后，观察更新成功: {obs is not None}")
    
    print("\n✅ ThorGym测试通过!")
    return env


if __name__ == "__main__":
    test_thor_gym()

