"""
测试Thor Skill实现（无ROS依赖版本）
"""
import sys
import os
import numpy as np

# 添加路径
sys.path.insert(0, os.path.dirname(__file__))

from thor_gym import ThorGym
from thor_base import ThorSkillBase
from thor_move_to import ThorMoveToSkill
from thor_pickup import ThorPickupSkill
from thor_put_object import ThorPutObjectSkill


def test_thor_base():
    """测试ThorSkillBase"""
    print("=" * 60)
    print("测试 ThorSkillBase")
    print("=" * 60)
    
    try:
        # 创建ThorGym环境
        print("初始化ThorGym...")
        env = ThorGym(scene="FloorPlan1")
        print("✓ ThorGym创建成功")
        
        # 创建ThorSkillBase（不使用VLM，避免需要API key）
        print("\n创建ThorSkillBase（无VLM）...")
        # 注意：如果不提供vlm，ThorSkillBase会尝试初始化GPT4V，需要OPENAI_API_KEY
        # 为了测试，我们可以跳过VLM初始化
        
        # 先测试不初始化VLM的情况（会失败，但我们看看错误信息）
        try:
            skill_base = ThorSkillBase(controller=env.controller, env=env)
            print("✓ ThorSkillBase创建成功（带VLM）")
        except (ValueError, KeyError) as e:
            if 'OPENAI_API_KEY' in str(e) or 'not set' in str(e):
                print(f"⚠ VLM未配置（这是正常的，如果不需要VLM）：{e}")
                print("  继续测试其他功能...")
                # 创建一个模拟的VLM对象
                class MockVLM:
                    def get_response(self, messages):
                        return '{"test": "response"}'
                
                skill_base = ThorSkillBase(vlm=MockVLM(), controller=env.controller, env=env)
                print("✓ ThorSkillBase创建成功（使用Mock VLM）")
            else:
                raise
        
        # 测试方法
        print("\n测试基本方法...")
        pos = skill_base.get_agent_position()
        print(f"✓ Agent位置: {pos}")
        
        rot = skill_base.get_agent_rotation()
        print(f"✓ Agent旋转: {rot}")
        
        objects = skill_base.get_visible_objects()
        print(f"✓ 可见物体数量: {len(objects)}")
        if len(objects) > 0:
            print(f"  示例物体: {objects[0].get('objectType', 'Unknown')} (pickupable: {objects[0].get('pickupable', False)})")
        
        # 测试其他方法
        print(f"✓ Gripper校正向量: {skill_base.gripper_correction_vec}")
        print(f"✓ get_group_name('left'): {skill_base.get_group_name('left')}")
        
        print("\n✅ ThorSkillBase测试通过!\n")
        return True, env
        
    except Exception as e:
        print(f"\n❌ ThorSkillBase测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_thor_move_to(env=None):
    """测试ThorMoveToSkill"""
    print("=" * 60)
    print("测试 ThorMoveToSkill")
    print("=" * 60)
    
    try:
        # 创建或使用现有环境
        if env is None:
            print("初始化ThorGym...")
            env = ThorGym(scene="FloorPlan1")
        else:
            print("使用现有ThorGym环境...")
        
        # 重置环境
        print("重置环境...")
        obs = env.reset()
        print("✓ 环境重置成功")
        
        # 获取初始位置
        initial_pos = env.get_agent_position()
        print(f"✓ 初始位置: {initial_pos}")
        
        # 创建Mock VLM（避免需要真实API key）
        class MockVLM:
            def get_response(self, messages):
                return '{"direction_to_move": "forward"}'
            def query(self, instructions, prompt_seq, history=None):
                return '{"direction_to_move": "forward"}'
        
        # 创建ThorMoveToSkill（使用oracle模式，不需要VLM）
        print("\n创建ThorMoveToSkill（oracle模式）...")
        skill = ThorMoveToSkill(
            controller=env.controller,
            env=env,
            oracle_action=False,  # 使用VLM（但用Mock）
            vlm=MockVLM(),
            run_dir="./test_output",
            prompt_args={
                'add_obj_id': False,  # 跳过GSAM，避免依赖
                'add_dist_info': False,
                'plot_direction': False,
            }
        )
        print("✓ ThorMoveToSkill创建成功")
        
        # 准备测试数据
        rgb = obs['tiago_head_image']
        depth = obs['tiago_head_depth']
        pcd = np.zeros((depth.shape[0], depth.shape[1], 3))  # 简化的pcd
        normals = None
        
        print("\n准备测试移动技能（不使用VLM，直接测试execute_move）...")
        
        # 直接测试execute_move方法（不通过step）
        print("\n测试execute_move方法...")
        test_directions = ['forward', 'backward', 'left', 'right']
        
        for direction in test_directions[:1]:  # 只测试forward，避免移动太远
            print(f"  测试方向: {direction}")
            success, error = skill.execute_move(direction)
            
            if success:
                print(f"  ✓ 移动 {direction} 成功")
            else:
                print(f"  ⚠ 移动 {direction} 失败: {error}")
        
        # 测试step方法（不执行，只测试结构）
        print("\n测试step方法（不执行，只测试代码结构）...")
        result = skill.step(
            env=env,
            rgb=rgb,
            depth=depth,
            pcd=pcd,
            normals=normals,
            query="move forward",
            execute=False,  # 不执行，只测试结构
            run_vlm=False,  # 不使用VLM，避免复杂依赖
            info={'save_key': 'test_001'},
            history=None,
            bboxes=None,
            mask_image=None,
        )
        
        print(f"✓ step方法调用成功")
        print(f"  返回结果类型: {type(result)}")
        print(f"  返回结果: success={result[0]}, error={result[1]}")
        
        # 检查位置是否改变
        if len(test_directions) > 0:
            new_pos = env.get_agent_position()
            print(f"\n✓ 当前位置: {new_pos}")
            
            if new_pos != initial_pos:
                print("✓ 位置已改变，移动功能正常!")
            else:
                print("  位置未改变（可能因为未执行或移动距离小）")
        
        print("\n✅ ThorMoveToSkill测试通过!\n")
        return True
        
    except Exception as e:
        print(f"\n❌ ThorMoveToSkill测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_thor_pickup(env=None):
    """测试ThorPickupSkill"""
    print("=" * 60)
    print("测试 ThorPickupSkill")
    print("=" * 60)
    
    try:
        if env is None:
            print("初始化ThorGym...")
            env = ThorGym(scene="FloorPlan1")
        else:
            print("使用现有ThorGym环境...")
        
        print("重置环境...")
        obs = env.reset()
        print("✓ 环境重置成功")
        
        # 创建Mock VLM
        class MockVLM:
            def get_response(self, messages):
                return '{"object_id": "A"}'
        
        # 创建ThorPickupSkill（不使用VLM推理，直接测试结构）
        print("\n创建ThorPickupSkill...")
        skill = ThorPickupSkill(
            controller=env.controller,
            env=env,
            oracle_position=False,
            use_vlm=False,  # 不使用VLM，避免复杂依赖
            vlm=MockVLM(),
            run_dir="./test_output",
            prompt_args={
                'add_dist_info': False,
            }
        )
        print("✓ ThorPickupSkill创建成功")
        
        # 测试基本方法
        print("\n测试基本方法...")
        objects = skill.get_visible_objects()
        print(f"✓ 可见物体数量: {len(objects)}")
        pickupable = [obj for obj in objects if obj.get('pickupable', False)]
        print(f"✓ 可抓取物体数量: {len(pickupable)}")
        if len(pickupable) > 0:
            print(f"  示例可抓取物体: {pickupable[0].get('objectType', 'Unknown')}")
        
        # 测试step方法结构（不执行，只测试代码结构）
        print("\n测试step方法（不执行，只测试代码结构）...")
        rgb = obs['tiago_head_image']
        depth = obs['tiago_head_depth']
        pcd = np.zeros((depth.shape[0], depth.shape[1], 3))
        normals = None
        
        result = skill.step(
            env=env,
            rgb=rgb,
            depth=depth,
            pcd=pcd,
            normals=normals,
            query="pick up the object",
            execute=False,  # 不执行，只测试结构
            run_vlm=False,  # 不使用VLM
            info={'save_key': 'test_pickup_001'},
            bboxes=None,
            mask_image=None,
        )
        
        print(f"✓ step方法调用成功")
        print(f"  返回结果: success={result[0]}, error={result[1]}")
        
        print("\n✅ ThorPickupSkill测试通过!\n")
        return True
        
    except Exception as e:
        print(f"\n❌ ThorPickupSkill测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_thor_put_object(env=None):
    """测试ThorPutObjectSkill"""
    print("=" * 60)
    print("测试 ThorPutObjectSkill")
    print("=" * 60)
    
    try:
        if env is None:
            print("初始化ThorGym...")
            env = ThorGym(scene="FloorPlan1")
        else:
            print("使用现有ThorGym环境...")
        
        print("重置环境...")
        obs = env.reset()
        print("✓ 环境重置成功")
        
        # 创建Mock VLM
        class MockVLM:
            def get_response(self, messages):
                return '{"receptacle_id": "A"}'
        
        # 创建ThorPutObjectSkill
        print("\n创建ThorPutObjectSkill...")
        skill = ThorPutObjectSkill(
            controller=env.controller,
            env=env,
            oracle_position=False,
            use_vlm=False,  # 不使用VLM
            vlm=MockVLM(),
            run_dir="./test_output",
            prompt_args={
                'add_dist_info': False,
            }
        )
        print("✓ ThorPutObjectSkill创建成功")
        
        # 测试基本方法
        print("\n测试基本方法...")
        is_holding = skill.is_holding_object()
        print(f"✓ Agent是否持有物体: {is_holding}")
        
        receptacles = skill.get_receptacles()
        print(f"✓ 可放置容器数量: {len(receptacles)}")
        if len(receptacles) > 0:
            print(f"  示例容器: {receptacles[0].get('objectType', 'Unknown')}")
        
        # 测试step方法结构（不执行，只测试代码结构）
        print("\n测试step方法（不执行，只测试代码结构）...")
        rgb = obs['tiago_head_image']
        depth = obs['tiago_head_depth']
        pcd = np.zeros((depth.shape[0], depth.shape[1], 3))
        normals = None
        
        # 注意：如果agent没有持有物体，step会返回失败
        result = skill.step(
            env=env,
            rgb=rgb,
            depth=depth,
            pcd=pcd,
            normals=normals,
            query="put the object on the table",
            execute=False,  # 不执行，只测试结构
            run_vlm=False,  # 不使用VLM
            info={'save_key': 'test_put_001'},
            bboxes=None,
            mask_image=None,
        )
        
        print(f"✓ step方法调用成功")
        print(f"  返回结果: success={result[0]}, error={result[1]}")
        
        print("\n✅ ThorPutObjectSkill测试通过!\n")
        return True
        
    except Exception as e:
        print(f"\n❌ ThorPutObjectSkill测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_basic_functionality():
    """测试基础功能（不需要AI2Thor环境）"""
    print("=" * 60)
    print("测试基础功能（无环境依赖）")
    print("=" * 60)
    
    try:
        # 测试导入
        print("测试模块导入...")
        from thor_base import ThorSkillBase
        from thor_move_to import ThorMoveToSkill, make_prompt, make_history_prompt
        from thor_pickup import ThorPickupSkill
        from thor_put_object import ThorPutObjectSkill
        print("✓ 所有模块导入成功")
        
        # 测试make_prompt函数
        print("\n测试make_prompt函数...")
        test_info = {
            'move_dist': 0.3,
            'add_dist_info': False,
        }
        instructions, task_prompt = make_prompt("move forward", test_info)
        print(f"✓ make_prompt成功")
        print(f"  指令长度: {len(instructions)} 字符")
        print(f"  任务提示长度: {len(task_prompt)} 字符")
        
        # 测试make_history_prompt函数
        print("\n测试make_history_prompt函数...")
        test_history = [
            {
                'query': 'test query',
                'text_direction': 'forward',
                'model_analysis': 'test analysis'
            }
        ]
        hist_inst, hist_desc, hist_analysis = make_history_prompt(test_history)
        print(f"✓ make_history_prompt成功")
        print(f"  历史描述数量: {len(hist_desc)}")
        
        print("\n✅ 基础功能测试通过!\n")
        return True
        
    except Exception as e:
        print(f"\n❌ 基础功能测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("\n" + "=" * 60)
    print("Thor Skill 测试套件（无ROS依赖版本）")
    print("=" * 60 + "\n")
    
    results = []
    
        # 测试基础功能（不需要环境）
    results.append(("基础功能", test_basic_functionality()))
    
    # 测试ThorSkillBase（需要AI2Thor环境）
    print("\n注意：以下测试需要AI2Thor环境")
    try:
        success, env = test_thor_base()
        results.append(("ThorSkillBase", success))
        
        # 测试ThorMoveToSkill（需要AI2Thor环境）
        if success and env:
            results.append(("ThorMoveToSkill", test_thor_move_to(env)))
        else:
            print("\n跳过ThorMoveToSkill测试（因为ThorSkillBase测试失败）")
            results.append(("ThorMoveToSkill", False))
        
        # 测试ThorPickupSkill（需要AI2Thor环境）
        if success and env:
            results.append(("ThorPickupSkill", test_thor_pickup(env)))
        else:
            print("\n跳过ThorPickupSkill测试")
            results.append(("ThorPickupSkill", False))
        
        # 测试ThorPutObjectSkill（需要AI2Thor环境）
        if success and env:
            results.append(("ThorPutObjectSkill", test_thor_put_object(env)))
        else:
            print("\n跳过ThorPutObjectSkill测试")
            results.append(("ThorPutObjectSkill", False))
    except Exception as e:
        print(f"\n⚠ AI2Thor环境测试跳过: {e}")
        print("  这可能是因为AI2Thor未安装或环境问题")
        results.append(("ThorSkillBase", False))
        results.append(("ThorMoveToSkill", False))
        results.append(("ThorPickupSkill", False))
        results.append(("ThorPutObjectSkill", False))
    
    # 总结
    print("=" * 60)
    print("测试总结")
    print("=" * 60)
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{name}: {status}")
    
    all_passed = all(r[1] for r in results)
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 所有测试通过!")
    else:
        print("⚠️  部分测试失败或跳过，请检查错误信息")
    print("=" * 60 + "\n")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
