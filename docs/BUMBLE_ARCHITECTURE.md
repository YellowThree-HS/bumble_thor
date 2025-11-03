# BUMBLE方法详解和代码架构

## 一、BUMBLE的核心方法

### 1.1 整体思想
BUMBLE（Building-wide Mobile Manipulation）的核心是**用视觉大模型（VLM）统一推理与执行**：
- **两层决策**：Skill Selector选技能 → Skill执行具体动作
- **视觉提示工程**：用GSAM标注图像中的物体，提供几何信息给VLM
- **历史记忆**：短期（当前episode）和长期（跨episode）

### 1.2 关键组件

#### 组件1：SkillSelector（技能选择器）
**功能**：根据当前场景和任务，决定下一步该执行哪个技能

**核心流程**：
```python
1. 输入：RGB图像 + Depth + 任务描述
2. GSAM检测所有物体，生成mask和bbox
3. 在图像上标注物体（A, B, C...）+ 距离信息
4. VLM分析：
   - 场景描述
   - 当前在建筑中的位置
   - 失败原因分析（如果有）
   - 执行计划
   - 下一个subtask
   - 对应的skill_name
5. 输出：{"subtask": "...", "skill_name": "move"}
```

**提示词特点**：
- 给出8个详细示例（取可乐、拿书等）
- 明确距离限制（抓取0.7m，推3.0m）
- 要求验证可行性
- JSON格式输出

#### 组件2：Skill（技能执行器）
**功能**：执行具体操作，如移动、抓取、开门等

**Skill种类**：
1. **MoveToSkill**：移动30cm，方向forward/backward/left/right
2. **PickupSkill**：抓取指定物体
3. **NavigateToPointSkill**：导航到地面某点
4. **GoToLandmarkSkill**：导航到地标（房间）
5. **PushObsGrSkill**：推地面障碍物
6. **OpenDoorSkill**：开门
7. **UseElevatorSkill / CallElevatorSkill**：用电梯

**每个Skill的执行流程**：
```python
1. 如果还没用GSAM检测物体，先检测
2. 在图像上标注物体+标注
   - Move: 加方向箭头 (F/L/R标记)
   - Pickup: 标注所有物体ID + 距离
3. VLM分析，输出参数：
   - Move: {"direction_to_move": "forward"}
   - Pickup: {"object_id": "C"}
4. 执行动作（调用机器人API）
5. 返回成功/失败
```

### 1.3 核心机制

#### 机制1：GSAM + VLM 视觉提示
**GSAM**（Grounded Segment Anything Model）：
- 输入：RGB图像 + 文字查询（如"all objects"）
- 输出：每个物体的mask和bbox
- 用途：物体检测，为VLM提供标注

**视觉提示工程**：
- 在图像上画圆圈标记物体位置（A, B, C...）
- 计算距离（从pcd到机器人）
- 有些技能加额外标注：
  - Move：方向箭头
  - Navigate：目标点

**目的**：让VLM"看懂"场景，知道物体在哪、多远、方向

#### 机制2：历史记忆
**短期记忆**（Episodic）：
- 当前episode的选择和执行记录
- 包含图像、推理、成功/失败
- 用于避免重复错误

**长期记忆**（Cross-episode）：
- 从以前的失败案例中学习
- 加载历史pkl文件
- 总结失败模式

**历史格式**：
```python
{
    'image': rgb图像,
    'query': 任务描述,
    'model_response': [subtask, skill_name],
    'full_response': VLM原始回答,
    'is_success': True/False,
    'env_reasoning': 失败原因,
    'distance_info': 距离字符串
}
```

## 二、代码架构

### 2.1 目录结构

```
bumble/
├── tiago/                    # Tiago机器人相关
│   ├── tiago_gym.py         # 环境封装（Gym接口）
│   ├── skills/              # 技能实现
│   │   ├── base.py          # SkillBase基类
│   │   ├── selector.py      # SkillSelector（最关键）
│   │   ├── move_to.py       # MoveToSkill
│   │   ├── pickup.py        # PickupSkill
│   │   ├── goto_landmark.py # GoToLandmarkSkill
│   │   └── ...
│   ├── prompters/           # VLM和视觉提示
│   │   ├── vlms.py          # VLM接口（GPT4V, Claude等）
│   │   ├── wrappers.py      # GSAM包装
│   │   ├── object_bbox.py   # 物体标注
│   │   ├── direction.py     # 方向标注
│   │   └── vip_utils.py     # VIP模型
│   ├── utils/               # 工具函数
│   │   ├── camera_utils.py  # 相机接口
│   │   ├── ros_utils.py     # ROS工具
│   │   └── ...
│   └── ...
├── utils/                    # 通用工具
│   ├── vision_utils.py      # get_obs函数
│   ├── transform_utils.py   # 坐标转换
│   └── utils.py             # 通用工具
└── ...
rw_eval.py                   # 主程序入口
```

### 2.2 核心类详解

#### SkillBase（所有Skill的基类）

```python
class SkillBase:
    # ROS相关（机器人控制）
    - tf_map, tf_odom, tf_base: 坐标变换
    - client: move_base客户端
    - head_pub/sub: 头部控制
    
    # 视觉和AI
    - vlm: 视觉大模型（GPT4V等）
    - _gsam: GSAM模型
    
    # 关键方法
    - get_object_bboxes(): 用GSAM检测物体
    - vlm_runner(): 统一VLM调用接口
    - create_history_msgs(): 构建历史消息
    - on_success/on_failure(): 成功/失败处理
    
    # 机器人控制
    - arm_goto_pose(): 移动机械臂
    - open_gripper/close_gripper(): 控制抓手
    - send_move_base_goal(): 移动基座
```

#### SkillSelector（继承自SkillBase）

```python
class SkillSelector(SkillBase):
    # 初始化
    - skill_descs: 技能描述列表
    - skill_names: 技能名称列表
    - prompt_args: 标注参数
    
    # step()方法流程
    1. get_object_bboxes() → GSAM检测所有物体
    2. bbox_prompt_img() → 标注图像（A,B,C...）
    3. create_history_msgs() → 构建历史
    4. vlm_runner() → 调用VLM
    5. get_param_from_response() → 解析JSON
    6. 返回: success, error, history, return_info
    
    # return_info包含
    - skill_name: 选中的技能
    - subtask: 子任务描述
    - bboxes, mask_image: GSAM结果（可复用）
```

#### PickupSkill示例

```python
class PickupSkill(SkillBase):
    # step()方法流程
    1. 复用GSAM结果或重新检测
    2. 标注图像（物体ID + 距离）
    3. VLM推理：{"object_id": "C"}
    4. 从pcd计算抓取位置
       - 最高点（z最大）
       - 最前点（x最小）
       - y居中
    5. 计算approach_pose和goto_pose
    6. 执行抓取
       - 移动到approach
       - 下降到物体
       - 关闭抓手
       - 抬起到approach
    7. 返回成功/失败
```

### 2.3 主程序流程（rw_eval.py）

```python
def main():
    # 1. 初始化
    - 加载VLM
    - 加载TF变换
    - 加载ROS客户端
    - 创建Skill列表
    - 创建SkillSelector
    
    # 2. 主循环
    for select_ind in range(n_skill_selection):
        # 2.1 Skill选择阶段
        obs_pp = VU.get_obs(env, tf_listener)
        success, error, history, info = selector_skill.step(
            env, rgb, depth, pcd, normals, 
            query=task_query,
            history=skill_histories['selection']
        )
        
        # 2.2 Skill执行阶段
        skill_name = info['skill_name']
        skill_obj = skill_name2obj[skill_name]
        
        success = skill_obj.step(
            env, rgb, depth, pcd, normals,
            query=subtask,
            execute=True,
            bboxes=info['bboxes'],  # 复用GSAM结果
            mask_image=info['mask_image']
        )
        
        # 2.3 更新历史
        skill_histories[skill_name].append(...)
        
        # 2.4 检查任务完成
        if user_confirm_complete():
            break
```

### 2.4 关键数据流

#### Observation数据流
```python
# 1. 从TiagoGym获取原始数据
obs = env._observation()
# 包含：
# - tiago_head_image: RGB图像 (480, 640, 3)
# - tiago_head_depth: 深度图像 (480, 640, 1)
# - right/left: 手臂状态
# - base: 基座状态

# 2. VU.get_obs()处理
obs_pp = VU.get_obs(env, tf_listener)
# 返回：
{
    'rgb': 转换后的RGB,
    'depth': 深度图,
    'cam_intr': 相机内参 (3x3),
    'cam_extr': 相机外参 (4x4),
    'pcd': 点云 (H, W, 3),
    'normals': 法向量 (H, W, 3)
}
```

#### VLM交互流程
```python
# 1. 图像标注
prompt_rgb, obj_bbox_list = bbox_prompt_img(
    rgb, bboxes, prompt_args, info
)
# 在图像上画圆圈+ID，计算距离

# 2. 编码图像
encoded_image = U.encode_image(prompt_rgb)
# base64编码

# 3. 构建prompt
instructions, task_prompt = make_prompt(
    task_desc=query,
    skill_descs=skill_descs,
    info=info
)
# instructions: 系统提示
# task_prompt: 任务描述

# 4. 调用VLM
response = vlm.query(
    instructions, 
    [task_prompt, encoded_image],
    history=history_msgs
)
# 得到JSON响应

# 5. 解析
skill_name = U.extract_json(response, 'skill_name')
subtask = U.extract_json(response, 'subtask')
```

## 三、关键技术点

### 3.1 为什么用GSAM？
- **泛化**：无需训练，直接检测任意物体
- **分割**：精确的mask，不是简单bbox
- **语言**：可以语言查询"all objects"

### 3.2 为什么标注图像？
VLM需要**结构和空间信息**：
- **结构**：哪个是物体（圆圈+A）
- **空间**：物体多远（距离数字）
- **方向**：移动方向（箭头）
- **联系**：物体与任务的关系

### 3.3 为什么用两层架构？
- **Selector层**：高层决策（去哪、做什么）
- **Skill层**：低层参数（方向、物体ID）
- **解耦**：让VLM专注各自层次

### 3.4 历史记忆如何工作？
- **短期**：当前episode的step-by-step记录
- **长期**：跨episode的失败案例
- **融合**：一起传给VLM，作为上下文

## 四、适配AI2Thor的关键点

### 4.1 需要替换的部分
1. **TiagoGym → ThorGym**：环境接口
2. **ROS API → AI2Thor API**：机器人控制
3. **RealSense → AI2Thor RGBD**：相机数据
4. **Moveit/IK → PickupObject**：机械臂控制
5. **TF系统 → AI2Thor坐标**：空间变换

### 4.2 可以保留的部分
1. **SkillSelector逻辑**：完全保留
2. **VLM调用**：完全保留
3. **GSAM接口**：可以保留或用AI2Thor替代
4. **视觉提示**：完全保留
5. **历史记忆**：完全保留

### 4.3 简化策略
对于快速验证：
1. 先用AI2Thor的`GetVisibleObjects`替代GSAM
2. 直接用`PickupObject`API，不模拟机械臂
3. 简化相机参数，用默认值
4. 先不做电梯/开门等复杂skill

## 五、执行流程图

```
┌─────────────────┐
│ 用户输入任务     │
│ "取可乐放茶几"   │
└────────┬────────┘
         ↓
┌─────────────────────────────┐
│ Step 1: Skill Selector      │
│ - GSAM检测物体              │
│ - 标注图像 (A,B,C...)       │
│ - VLM分析 → 选skill          │
│ 输出: skill_name="goto"     │
└────────┬────────────────────┘
         ↓
┌─────────────────────────────┐
│ Step 2: GoToLandmarkSkill   │
│ - VLM选地标/房间            │
│ - 执行导航                   │
│ 输出: success=True           │
└────────┬────────────────────┘
         ↓
┌─────────────────────────────┐
│ Step 3: Skill Selector      │
│ VLM: 现在在厨房，需要抓可乐 │
│ 输出: skill_name="pickup"   │
└────────┬────────────────────┘
         ↓
┌─────────────────────────────┐
│ Step 4: PickupSkill         │
│ - VLM选物体ID               │
│ - 计算抓取点                 │
│ - 执行抓取                   │
│ 输出: success=True           │
└────────┬────────────────────┘
         ↓
     (重复直到完成)
```

## 六、总结

BUMBLE的核心创新：
1. **视觉提示工程**：GSAM + 标注让VLM理解几何
2. **分层决策**：Selector选技能，Skill配参数
3. **历史记忆**：从失败中学习
4. **统一架构**：VLM主导推理和执行

适配AI2Thor时：
- **复用**：Selector、VLM、提示逻辑
- **替换**：环境、机器人API
- **简化**：先验证核心流程

