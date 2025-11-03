"""
查看AI2Thor场景环境信息
展示FloorPlan1的场景详情、物体列表和截图
"""
import sys
import os
import numpy as np
from termcolor import colored

# 添加路径
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from thor_gym import ThorGym
import bumble.utils.utils as U

def view_scene(scene_name="FloorPlan1"):
    """查看指定场景的详细信息"""
    print(colored("="*70, 'cyan'))
    print(colored(f"查看AI2Thor场景: {scene_name}", 'cyan'))
    print(colored("="*70, 'cyan'))
    
    try:
        # 初始化环境
        print("\n[1/5] 初始化环境...")
        env = ThorGym(scene=scene_name)
        obs = env.reset()
        print(colored("✅ 环境初始化成功", 'green'))
        
        # 获取agent信息
        print("\n[2/5] 获取Agent信息...")
        event = env.controller.last_event
        agent = event.metadata['agent']
        agent_pos = agent['position']
        agent_rot = agent['rotation']
        agent_horizon = agent['cameraHorizon']
        
        print(f"  Agent位置: ({agent_pos['x']:.2f}, {agent_pos['y']:.2f}, {agent_pos['z']:.2f})")
        print(f"  Agent旋转: {agent_rot}")
        print(f"  相机水平角度: {agent_horizon}")
        
        # 获取所有物体
        print("\n[3/5] 获取场景中的物体...")
        objects = env.get_visible_objects()
        print(f"  总物体数: {len(objects)}")
        
        # 分类统计
        pickupable_objects = [obj for obj in objects if obj.get('pickupable', False)]
        visible_objects = [obj for obj in objects if obj.get('visible', False)]
        
        print(f"  可抓取物体数: {len(pickupable_objects)}")
        print(f"  当前可见物体数: {len(visible_objects)}")
        
        # 按类型分组
        obj_types = {}
        for obj in objects:
            obj_type = obj.get('objectType', 'Unknown')
            if obj_type not in obj_types:
                obj_types[obj_type] = []
            obj_types[obj_type].append(obj)
        
        print(f"\n  物体类型统计:")
        for obj_type, objs in sorted(obj_types.items()):
            print(f"    {obj_type}: {len(objs)} 个")
        
        # 显示前10个物体的详细信息
        print(f"\n  前10个物体详情:")
        for i, obj in enumerate(objects[:10]):
            name = obj.get('name', 'Unknown')
            obj_type = obj.get('objectType', 'Unknown')
            pickupable = obj.get('pickupable', False)
            visible = obj.get('visible', False)
            pos = obj.get('position', {})
            
            status = ""
            if visible:
                status += colored(" [可见]", 'green')
            if pickupable:
                status += colored(" [可抓取]", 'yellow')
            
            print(f"    {i+1}. {name} ({obj_type})")
            print(f"       位置: ({pos.get('x', 0):.2f}, {pos.get('y', 0):.2f}, {pos.get('z', 0):.2f}){status}")
        
        # 查找常见物体（用于"取可乐放到茶几"任务）
        print(f"\n  任务相关物体查找:")
        target_keywords = ['可乐', 'soda', 'Coke', '茶几', 'coffee table', 'table', 'kitchen']
        found_objects = []
        for obj in objects:
            name = obj.get('name', '').lower()
            obj_type = obj.get('objectType', '').lower()
            for keyword in target_keywords:
                if keyword.lower() in name or keyword.lower() in obj_type:
                    found_objects.append(obj)
                    break
        
        if found_objects:
            for obj in found_objects[:5]:
                name = obj.get('name', 'Unknown')
                obj_type = obj.get('objectType', 'Unknown')
                pickupable = obj.get('pickupable', False)
                print(f"    - {name} ({obj_type}) {'[可抓取]' if pickupable else ''}")
        else:
            print("    未找到任务相关的常见物体（可能需要搜索其他房间）")
        
        # 保存截图
        print("\n[4/5] 保存场景截图...")
        output_dir = os.path.join('experiments', 'scene_viewer')
        os.makedirs(output_dir, exist_ok=True)
        
        rgb = obs['tiago_head_image']
        screenshot_path = os.path.join(output_dir, f'{scene_name}_initial_view.png')
        U.save_image(rgb, screenshot_path)
        print(colored(f"  ✅ 截图已保存: {screenshot_path}", 'green'))
        
        # 尝试旋转查看不同角度
        print("\n[5/5] 尝试旋转查看不同角度...")
        angles = [90, 180, 270]
        for angle in angles:
            print(f"  旋转到 {angle} 度...")
            if angle == 90:
                env.controller.step(action="RotateRight")
            elif angle == 180:
                env.controller.step(action="RotateRight")
                env.controller.step(action="RotateRight")
            elif angle == 270:
                env.controller.step(action="RotateLeft")
            
            obs = env._observation()
            rgb = obs['tiago_head_image']
            screenshot_path = os.path.join(output_dir, f'{scene_name}_angle_{angle}.png')
            U.save_image(rgb, screenshot_path)
            print(f"    ✅ 截图已保存: {screenshot_path}")
        
        # 重置到初始位置
        env.controller.step(action="RotateRight")  # 转回原位
        
        print("\n" + colored("="*70, 'green'))
        print(colored("场景查看完成!", 'green'))
        print(colored(f"截图保存在: {output_dir}", 'green'))
        print(colored("="*70, 'green'))
        
        return env, objects
        
    except Exception as e:
        print(colored(f"❌ 错误: {e}", 'red'))
        import traceback
        print(traceback.format_exc())
        return None, None


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='查看AI2Thor场景信息')
    parser.add_argument('--scene', type=str, default='FloorPlan1',
                        help='场景名称 (例如: FloorPlan1, FloorPlan10)')
    
    args = parser.parse_args()
    
    print("\n📝 说明:")
    print("  - FloorPlan1 是代码中设置的默认场景，不是AI2Thor库的默认值")
    print("  - AI2Thor有120个场景：厨房(1-30)、客厅(31-60)、卧室(61-90)、浴室(91-120)")
    print("  - FloorPlan1属于厨房场景类别")
    print("  - 你可以在浏览器查看: https://ai2thor.allenai.org/\n")
    
    view_scene(args.scene)

