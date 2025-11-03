# BUMBLE单层任务 - AI2Thor适配指南

## 目标
实现"去厨房取可乐放到茶几"的单层任务，将BUMBLE的决策逻辑应用到AI2Thor仿真环境。

## 核心理念
**无需ROS，直接移植BUMBLE的决策+SoM提示+技能参数化逻辑，技能层用AI2Thor的API实现**

## 快速开始

### 📚 核心文档
1. **[IMPLEMENTATION_STEPS.md](IMPLEMENTATION_STEPS.md)** - 详细实施步骤
2. **[BUMBLE_ARCHITECTURE.md](BUMBLE_ARCHITECTURE.md)** - BUMBLE方法和架构详解 ⭐

### 核心架构
```
BUMBLE核心组件:
├── SkillSelector (VLM选择技能)
├── 技能库 (Move/Pickup/Put等)
└── 环境适配层 (ThorGym替代TiagoGym)
```

### 关键文件
- `IMPLEMENTATION_STEPS.md` - 详细实施步骤
- 计划创建：
  - `bumble/thor_gym.py` - AI2Thor环境适配器
  - `bumble/utils/thor_vision_utils.py` - 视觉工具
  - `thor_eval.py` - 主程序入口

### 推荐场景
- `FloorPlan1`: 单层厨房
- `FloorPlan10`: 厨房+客厅混合
- `FloorPlan28`: 大房间

## 核心挑战
1. ✅ ROS依赖 → `skip_ros=True`
2. ✅ 坐标系转换 → Agent位置作为base
3. ✅ 机械臂模拟 → PickupObject API
4. ✅ 深度图 → AI2Thor原生支持
5. ✅ GSAM集成 → 先用原生GetVisibleObjects