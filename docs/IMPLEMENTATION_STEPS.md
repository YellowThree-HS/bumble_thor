# AI2Thor单层任务实施步骤

## 目标
实现"去厨房取可乐放到茶几"的单层任务，将BUMBLE的决策逻辑应用到AI2Thor仿真环境。

## 整体架构思路

```
BUMBLE核心组件:
├── SkillSelector (VLM选择技能)
├── 技能库
│   ├── GoToLandmarkSkill
│   ├── NavigateToPointSkill  
│   ├── MoveToSkill
│   ├── PickupSkill
│   └── PutObjectSkill (需要添加)
└── 环境适配层
    └── ThorGym (替代TiagoGym)
```

## 详细实施步骤

### 第二步：创建ThorGym适配器 (2-3小时)

#### 2.1 文件位置
`bumble/thor_gym.py`

#### 2.2 核心功能
- 实现 `gym.Env` 接口
- 提供与`TiagoGym`兼容的observation_space和action_space
- 将AI2Thor的API映射到BUMBLE需要的格式

#### 2.3 关键映射

**Observation映射:**
```python
# AI2Thor输出
rgb = event.cv2img  # RGB图像
depth = None  # 需要深度图则需额外处理

# 转换为BUMBLE格式
obs = {
    'tiago_head_image': rgb[:,:,::-1],  # BGR->RGB
    'tiago_head_depth': depth or zeros,
    'right': np.array([x,y,z,qx,qy,qz,qw,gripper]),
    'left': np.array([x,y,z,qx,qy,qz,qw,gripper]),
    'base': np.array([x,y,theta]),
}
```

**Action映射:**
```python
# BUMBLE输出action['base'] = [vx, vy, vtheta]
# 转换为AI2Thor动作
if vx > threshold:
    controller.step(action="MoveAhead")
if vtheta > threshold:
    controller.step(action="RotateRight")
elif vtheta < -threshold:
    controller.step(action="RotateLeft")
```

#### 2.4 相机接口适配
```python
class ThorCamera:
    def get_img(self):
        return self.controller.last_event.cv2img
    
    def get_depth(self):
        # AI2Thor深度图需要特殊处理
        return self.controller.last_event.depth_frame if hasattr else None
```

### 第三步：适配Vision Utils (1-2小时)

#### 3.1 问题
`bumble/utils/vision_utils.py`中的`get_obs`依赖ROS的TF系统获取相机位姿。

#### 3.2 解决方案
创建`bumble/utils/thor_vision_utils.py`:
```python
def get_thor_obs(env, return_normal=False):
    """ThorGym专用的get_obs"""
    obs = env._observation()
    
    # 获取RGB和深度
    rgb = obs['tiago_head_image'][:, :, ::-1].astype(np.uint8)
    depth = obs['tiago_head_depth']
    
    # 模拟相机内参和外参
    cam_intr = get_thor_intrinsics()  # 从AI2Thor获取或设置默认值
    cam_extr = get_thor_extrinsics()  # 默认单位矩阵或根据agent位置计算
    
    # 生成pcd和normals
    pos, pcd, normals = pixels2pos(...)
    
    return {
        'rgb': rgb,
        'depth': depth,
        'cam_intr': cam_intr,
        'cam_extr': cam_extr,
        'pcd': pcd,
        'normals': normals,
    }
```

### 第四步：实现Thor版本的Skill (4-6小时)

#### 4.1 创建基础类
`bumble/tiago/skills/thor_base.py`

继承自`SkillBase`，但移除ROS依赖：
```python
class ThorSkillBase(SkillBase):
    def __init__(self, *args, **kwargs):
        # 跳过ROS初始化
        kwargs['skip_ros'] = True
        super().__init__(*args, **kwargs)
```

#### 4.2 实现MoveToSkill
使用AI2Thor的导航API:
```python
class ThorMoveToSkill(MoveToSkill, ThorSkillBase):
    def execute_move(self, direction):
        """执行移动"""
        if direction == 'forward':
            event = self.controller.step(action="MoveAhead")
        elif direction == 'left':
            event = self.controller.step(action="MoveLeft")
        # ... 其他方向
        
        success = event.metadata['lastActionSuccess']
        return success, None
```

#### 4.3 实现PickupSkill
```python
class ThorPickupSkill(PickupSkill, ThorSkillBase):
    def execute_pickup(self, object_id):
        """拾取物体"""
        event = self.controller.step(action="PickupObject", objectId=object_id)
        success = event.metadata['lastActionSuccess']
        return success, None
```

#### 4.4 实现PutObjectSkill
```python
class ThorPutObjectSkill(ThorSkillBase):
    def execute_put(self, receptacle_id):
        """放置物体"""
        event = self.controller.step(action="PutObject", receptacleObjectId=receptacle_id)
        success = event.metadata['lastActionSuccess']
        return success, None
```

### 第五步：创建简化的主程序 (2-3小时)

#### 5.1 文件位置
`thor_eval.py`

#### 5.2 核心逻辑
```python
def main():
    # 初始化ThorGym
    env = ThorGym(scene="FloorPlan1")  # 或FloorPlan10
    
    # 初始化SkillSelector
    skills = [
        ThorMoveToSkill(...),
        ThorPickupSkill(...),
        ThorPutObjectSkill(...),
    ]
    selector = SkillSelector(skills)
    
    # 主循环
    task_query = "去厨房取可乐放到茶几"
    for step in range(max_steps):
        # Skill选择
        rgb, depth, pcd, normals = get_thor_obs(env)
        success, info = selector.step(env, rgb, depth, pcd, normals, task_query)
        
        # Skill执行
        skill_name = info['skill_name']
        skill_obj = skill_dict[skill_name]
        success = skill_obj.step(...)
        
        if task_complete:
            break
```

### 第六步：处理GSAM/VLM集成 (2-3小时)

#### 6.1 GSAM适配
- BUMBLE使用GSAM做物体检测
- AI2Thor可以直接用`GetVisibleObjects`获取物体
- 建议：先用AI2Thor原生API，后期集成GSAM

#### 6.2 简化方案
```python
def get_visible_objects_thor(controller):
    """获取可见物体"""
    event = controller.step(action="GetVisibleObjects")
    objects = event.metadata['objects']
    
    # 过滤可交互物体
    pickable = [obj for obj in objects if obj['pickupable']]
    
    # 生成"mask_image"等价物
    # 可以用bbox覆盖层
    return pickable, mask_image
```

### 第七步：测试和调试 (持续)

#### 7.1 单元测试
```bash
python test_thor_gym.py     # 测试环境
python test_thor_skills.py  # 测试技能
```

#### 7.2 集成测试
```bash
python thor_eval.py --task "取可乐" --scene FloorPlan1
```

## 关键挑战和解决方案

### 1. ROS依赖
**问题:** BUMBLE大量使用ROS
**解决:** 
- `skip_ros=True`跳过ROS初始化
- 创建mock的TF系统或直接返回默认值

### 2. 坐标系
**问题:** BUMBLE使用机器人坐标系，AI2Thor使用世界坐标
**解决:** 
- Agent位置作为"base_footprint"
- 计算相对偏移

### 3. 机械臂控制
**问题:** AI2Thor没有真实机械臂
**解决:**
- 抓取使用`PickupObject` API
- 模拟手臂状态返回

### 4. 深度图
**问题:** 需要depth做pcd
**解决:**
- AI2Thor支持depth，需设置`renderDepthImage=True`
- 或先用RGB-only版本验证

### 5. 相机参数
**问题:** 需要cam_intr/cam_extr
**解决:**
- AI2Thor可查询相机参数
- 或使用固定默认值

## 快速验证路径

如果要**快速验证核心逻辑**，按以下顺序：

1. ✅ 实现`ThorGym`基础框架（只返回RGB）
2. ✅ 实现简化版`get_thor_obs`（无深度）
3. ✅ 实现一个Skill（如`ThorPickupSkill`）
4. ✅ 测试Skill Selector能否选择正确的skill
5. ✅ 接入完整VLM流程

## AI2Thor关键API速查

```python
# 基础移动
controller.step(action="MoveAhead")
controller.step(action="RotateRight")
controller.step(action="RotateLeft")
controller.step(action="Rotate", rotation=90)  # 精确角度

# 物体操作
controller.step(action="PickupObject", objectId=obj_id)
controller.step(action="PutObject", receptacleObjectId=recept_id)
controller.step(action="DropHandObject")

# 信息获取
event = controller.step(action="GetVisibleObjects")
event = controller.step(action="GetReachablePositions")
objects = event.metadata['objects']
agent_pos = event.metadata['agent']['position']

# 高级导航
event = controller.step(action="Navigate", x=x, y=y)  # 导航到坐标
controller.step(action="Teleport", x=x, y=y)  # 瞬移
```

## 推荐场景

- `FloorPlan1`: 单层厨房场景
- `FloorPlan10`: 厨房+客厅混合
- `FloorPlan28`: 大房间，有冰箱、抽屉等

## 下一步扩展

1. 添加`GotoLandmarkSkill`（需要场景先验知识）
2. 集成真实GSAM
3. 支持多房间导航
4. 添加长期记忆
5. 真实机器人部署

## 参考资源

- AI2Thor文档: https://ai2thor.allenai.org/
- BUMBLE论文: https://arxiv.org/abs/2410.06237
- GSAM: https://github.com/IDEA-Research/Grounded-Segment-Anything

