"""简单测试AI2Thor是否能初始化"""
from ai2thor.controller import Controller
import os

print("尝试初始化AI2Thor...")

try:
    # 最简单的初始化
    controller = Controller(scene="FloorPlan1")
    print("✅ AI2Thor初始化成功!")
    
    # 测试获取物体
    event = controller.step(action="GetVisibleObjects")
    print(f"场景中有 {len(event.metadata['objects'])} 个物体")
    
    # 测试移动
    event = controller.step(action="MoveAhead")
    print(f"移动执行: {event.metadata['lastActionSuccess']}")
    
    print("\n🎉 基本功能测试通过!")
    
except Exception as e:
    print(f"❌ 错误: {e}")
    print("\n提示:")
    print("1. 检查是否安装了ai2thor: pip install ai2thor")
    print("2. 可能需要xserver或headless模式")
    print("3. 可以尝试设置DISPLAY环境变量")

