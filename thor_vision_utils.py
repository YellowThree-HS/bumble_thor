"""
AI2Thor Vision Utils - 适配BUMBLE的vision_utils.py
处理相机参数、生成点云和法向量
"""
import numpy as np
import sys
import os

# 添加bumble路径以便导入vision_utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from bumble.utils import vision_utils
from bumble.utils import transform_utils as T


def get_thor_camera_intrinsics(controller, width=640, height=480):
    """
    从AI2Thor获取相机内参
    
    Args:
        controller: AI2Thor Controller实例
        width: 图像宽度（默认640）
        height: 图像高度（默认480）
    
    Returns:
        cam_intr: 3x3相机内参矩阵
    """
    event = controller.last_event
    
    # 尝试从metadata获取相机内参
    if hasattr(event.metadata, 'cameraIntrinsics'):
        intr = event.metadata.cameraIntrinsics
        if intr is not None:
            # AI2Thor的相机内参可能是(fx, fy, cx, cy)格式或矩阵
            if isinstance(intr, (list, np.ndarray)):
                if len(intr) == 4:
                    fx, fy, cx, cy = intr
                    cam_intr = np.array([
                        [fx, 0, cx],
                        [0, fy, cy],
                        [0, 0, 1]
                    ], dtype=np.float32)
                    return cam_intr
    
    # 如果无法获取，使用默认内参（基于常见RGB相机）
    # 假设视场角约60度
    fx = fy = width / (2 * np.tan(np.radians(30)))
    cx = width / 2.0
    cy = height / 2.0
    
    cam_intr = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float32)
    
    return cam_intr


def get_thor_camera_extrinsics(controller):
    """
    从AI2Thor的agent位姿计算相机外参
    
    Args:
        controller: AI2Thor Controller实例
    
    Returns:
        cam_extr: 4x4相机外参矩阵（世界坐标系到相机坐标系）
    """
    event = controller.last_event
    metadata = event.metadata
    
    # 获取agent位置和旋转
    agent = metadata.get('agent', {})
    position_raw = agent.get('position', [0.0, 0.0, 0.0])
    rotation = agent.get('rotation', {})
    
    # 处理position：可能是字典 {'x': ..., 'y': ..., 'z': ...} 或列表 [x, y, z]
    if isinstance(position_raw, dict):
        position = [
            position_raw.get('x', 0.0),
            position_raw.get('y', 0.0),
            position_raw.get('z', 0.0)
        ]
    elif isinstance(position_raw, (list, tuple, np.ndarray)):
        position = list(position_raw)[:3]  # 确保是列表且只有3个元素
        if len(position) < 3:
            position.extend([0.0] * (3 - len(position)))
    else:
        position = [0.0, 0.0, 0.0]
    
    # AI2Thor的旋转通常是欧拉角（y轴向上，绕y轴旋转）
    # rotation格式可能是: {'x': 0, 'y': 90, 'z': 0} 或字典
    if isinstance(rotation, dict):
        yaw = rotation.get('y', 0.0)  # 绕y轴旋转（偏航角）
        pitch = rotation.get('x', 0.0)  # 俯仰角（通常为0）
        roll = rotation.get('z', 0.0)  # 翻滚角（通常为0）
    else:
        # 如果rotation是其他格式，尝试转换
        yaw = 0.0
        pitch = 0.0
        roll = 0.0
    
    # 将欧拉角转换为旋转矩阵（ZYX顺序，因为y轴是向上的）
    # 注意：AI2Thor中通常是绕y轴旋转（偏航），然后可能需要考虑相机朝向
    # 相机通常朝向agent的前方（x正方向）
    
    # 计算旋转矩阵（绕y轴旋转）
    yaw_rad = np.radians(yaw)
    cos_yaw = np.cos(yaw_rad)
    sin_yaw = np.sin(yaw_rad)
    
    # 旋转矩阵（绕y轴）
    rot_y = np.array([
        [cos_yaw, 0, sin_yaw],
        [0, 1, 0],
        [-sin_yaw, 0, cos_yaw]
    ], dtype=np.float32)
    
    # AI2Thor坐标系：x=向前，y=向上，z=向右
    # 相机坐标系：z=向前，x=向右，y=向下
    # 需要从AI2Thor坐标系转换到相机坐标系
    # 旋转矩阵：将AI2Thor的xyz转换为相机的zxy（然后y取反）
    coord_transform = np.array([
        [0, 0, 1],   # AI2Thor的z -> 相机的x
        [-1, 0, 0],  # AI2Thor的x -> 相机的-y
        [0, 1, 0]    # AI2Thor的y -> 相机的z
    ], dtype=np.float32)
    
    # 组合旋转：先应用坐标系转换，再应用agent旋转
    rot_matrix = coord_transform @ rot_y
    
    # 构建4x4外参矩阵
    cam_extr = np.eye(4, dtype=np.float32)
    cam_extr[:3, :3] = rot_matrix
    cam_extr[:3, 3] = np.array(position, dtype=np.float32)
    
    # 由于相机通常在agent上方，需要调整位置
    # AI2Thor中相机高度通常约为1.5m（相对于agent）
    # 这里我们假设相机在agent位置上方约0.5个单位（可根据实际情况调整）
    camera_height_offset = 0.5
    cam_extr[1, 3] += camera_height_offset  # y坐标（高度）增加
    
    return cam_extr


def get_obs(env, return_normal=False):
    """
    适配BUMBLE的get_obs函数，用于AI2Thor环境
    
    Args:
        env: ThorGym环境实例
        return_normal: 是否计算法向量
    
    Returns:
        dict包含:
            - rgb: RGB图像 (H, W, 3)
            - depth: 深度图 (H, W, 1)
            - cam_intr: 相机内参矩阵 (3, 3)
            - cam_extr: 相机外参矩阵 (4, 4)
            - pcd: 点云 (H, W, 3)
            - normals: 法向量 (H, W, 3) 或 None
    """
    # 获取环境观察
    obs = env._observation()
    
    # 提取RGB和深度图
    rgb = obs['tiago_head_image']
    # 确保RGB是uint8格式，且是RGB（不是BGR）
    if rgb.dtype != np.uint8:
        rgb = rgb.astype(np.uint8)
    # 如果深度是BGR格式，转换为RGB
    if rgb.shape[2] == 3:
        # AI2Thor的cv2img已经是RGB格式，但为了兼容性检查
        pass
    
    depth = obs['tiago_head_depth']
    # 确保深度图是float32格式，且是2D或3D
    if depth.ndim == 3:
        depth = depth.squeeze()
    if depth.dtype != np.float32:
        depth = depth.astype(np.float32)
    
    # 获取相机内参
    cam_intr = get_thor_camera_intrinsics(env.controller, width=rgb.shape[1], height=rgb.shape[0])
    
    # 获取相机外参
    cam_extr = get_thor_camera_extrinsics(env.controller)
    
    # 使用vision_utils中的pixels2pos生成点云和法向量
    # 传递图像中心点（用于兼容性，实际pcd会包含所有点）
    center_pixel = np.asarray([(rgb.shape[0] // 2, rgb.shape[1] // 2)])
    
    pos, pcd, normals = vision_utils.pixels2pos(
        pixels=center_pixel,
        depth=depth,
        cam_intr=cam_intr,
        cam_extr=cam_extr,
        return_normal=return_normal,
    )
    
    return {
        'rgb': rgb,
        'depth': depth,
        'cam_intr': cam_intr,
        'cam_extr': cam_extr,
        'pcd': pcd,
        'normals': normals,
    }


def test_thor_vision_utils():
    """测试thor_vision_utils功能"""
    print("测试Thor Vision Utils...")
    
    # 导入ThorGym
    from thor_gym import ThorGym
    
    # 创建环境
    print("初始化ThorGym...")
    env = ThorGym(scene="FloorPlan1")
    
    # 重置环境
    print("重置环境...")
    obs = env.reset()
    
    # 测试get_obs
    print("调用get_obs...")
    vision_obs = get_obs(env, return_normal=False)
    
    print(f"RGB shape: {vision_obs['rgb'].shape}")
    print(f"Depth shape: {vision_obs['depth'].shape}")
    print(f"Camera intrinsics shape: {vision_obs['cam_intr'].shape}")
    print(f"Camera extrinsics shape: {vision_obs['cam_extr'].shape}")
    print(f"PCD shape: {vision_obs['pcd'].shape}")
    print(f"Camera intrinsics:\n{vision_obs['cam_intr']}")
    print(f"Camera extrinsics (position): {vision_obs['cam_extr'][:3, 3]}")
    
    # 测试带法向量的版本
    print("\n测试带法向量的版本...")
    vision_obs_with_normals = get_obs(env, return_normal=True)
    if vision_obs_with_normals['normals'] is not None:
        print(f"Normals shape: {vision_obs_with_normals['normals'].shape}")
    else:
        print("Normals为None")
    
    print("\n✅ Thor Vision Utils测试通过!")
    return vision_obs


if __name__ == "__main__":
    test_thor_vision_utils()

