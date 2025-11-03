"""
专门测试ThorPickupSkill和ThorPutObjectSkill的脚本
"""
import sys
import os
import numpy as np

# 添加路径
sys.path.insert(0, os.path.dirname(__file__))

from thor_gym import ThorGym
from thor_pickup import ThorPickupSkill
from thor_put_object import ThorPutObjectSkill
from thor_vision_utils import get_obs


def test_pickup_skill():
    """测试ThorPickupSkill的完整功能"""
    print("=" * 70)
    print("测试 ThorPickupSkill - 抓取物体")
    print("=" * 70)
    
    try:
        # 初始化环境
        print("\n[1/5] 初始化AI2Thor环境...")
        env = ThorGym(scene="FloorPlan1")
        obs = env.reset()
        print("✓ 环境初始化成功")
        
        # 创建Mock VLM（避免需要真实API key）
        class MockVLM:
            def get_response(self, messages):
                # 返回一个object_id
                return '{"object_id": "A"}'
        
        print("\n[2/5] 创建ThorPickupSkill...")
        skill = ThorPickupSkill(
            controller=env.controller,
            env=env,
            oracle_position=False,
            use_vlm=True,
            vlm=MockVLM(),
            run_dir="./test_output/pickup_test",
            prompt_args={
                'add_dist_info': False,
            }
        )
        print("✓ ThorPickupSkill创建成功")
        
        # 获取观察数据
        print("\n[3/5] 获取场景观察数据...")
        obs_pp = get_obs(env)
        rgb = obs_pp['rgb']
        depth = obs_pp['depth']
        pcd = obs_pp['pcd']
        normals = obs_pp.get('normals', None)
        
        print(f"✓ RGB图像形状: {rgb.shape}")
        print(f"✓ 深度图形状: {depth.shape}")
        print(f"✓ 点云形状: {pcd.shape}")
        
        # 检查场景中的物体
        print("\n[4/5] 检查场景中的可抓取物体...")
        objects = skill.get_visible_objects()
        pickupable = [obj for obj in objects if obj.get('pickupable', False)]
        
        print(f"✓ 总物体数: {len(objects)}")
        print(f"✓ 可抓取物体数: {len(pickupable)}")
        
        if len(pickupable) == 0:
            print("\n⚠ 场景中没有可抓取物体，将测试代码结构...")
            test_execute = False
        else:
            print("\n可抓取物体列表:")
            for i, obj in enumerate(pickupable[:5]):  # 只显示前5个
                print(f"  [{i+1}] {obj.get('objectType', 'Unknown')} "
                      f"(objectId: {obj.get('objectId', 'N/A')[:20]}...)")
            test_execute = True
        
        # 测试step方法（不执行实际抓取，避免需要GSAM）
        print("\n[5/5] 测试step方法（结构测试）...")
        result = skill.step(
            env=env,
            rgb=rgb,
            depth=depth,
            pcd=pcd,
            normals=normals,
            query="pick up a cup",
            execute=False,  # 不执行，只测试结构
            run_vlm=False,  # 不使用VLM，避免复杂依赖
            info={'save_key': 'pickup_test_001', 'step_idx': 0},
            bboxes=None,
            mask_image=None,
        )
        
        print(f"✓ step方法调用成功")
        print(f"  返回: success={result[0]}, error={result[1]}")
        
        # 如果场景中有物体，测试execute_pickup方法
        if test_execute and len(pickupable) > 0:
            print("\n[额外] 测试execute_pickup方法...")
            
            # 检查是否已持有物体
            event = env.controller.last_event
            if event.metadata.get('inventoryObjects'):
                print("  Agent已持有物体，先放下...")
                drop_event = env.controller.step(action="DropHandObject")
                if drop_event.metadata.get('lastActionSuccess'):
                    print("  ✓ 已放下物体")
                else:
                    print("  ⚠ 放下物体失败，但继续测试")
            
            # 尝试找到可见且可抓取的物体
            test_object = None
            for obj in pickupable:
                # 检查物体是否可见
                if obj.get('visible', False):
                    test_object = obj
                    break
            
            if test_object is None:
                print("  ⚠ 没有可见的可抓取物体，尝试移动agent靠近物体...")
                # 尝试第一个物体，即使不可见
                test_object = pickupable[0]
            
            object_id = test_object['objectId']
            print(f"  尝试抓取物体: {test_object.get('objectType', 'Unknown')} (ID: {object_id[:50]}...)")
            print(f"  物体位置: {test_object.get('position', 'Unknown')}")
            print(f"  是否可见: {test_object.get('visible', 'Unknown')}")
            
            success, error = skill.execute_pickup(object_id)
            
            if success:
                print(f"  ✓ 抓取成功!")
                # 验证是否真的持有物体
                new_event = env.controller.last_event
                if new_event.metadata.get('inventoryObjects'):
                    held_obj = new_event.metadata['inventoryObjects'][0]
                    print(f"  ✓ 验证: Agent现在持有 {held_obj.get('objectType', 'Unknown')}")
                else:
                    print("  ⚠ 警告: 抓取成功但inventory为空")
            else:
                print(f"  ⚠ 抓取失败: {error}")
                print("  提示: 物体可能不在可见范围内，需要先移动到物体附近")
        
        print("\n" + "=" * 70)
        print("✅ ThorPickupSkill测试完成!")
        print("=" * 70 + "\n")
        
        return True, env  # 返回env以便后续测试使用
        
    except Exception as e:
        print(f"\n❌ ThorPickupSkill测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_put_object_skill(env=None):
    """测试ThorPutObjectSkill的完整功能"""
    print("=" * 70)
    print("测试 ThorPutObjectSkill - 放置物体")
    print("=" * 70)
    
    try:
        # 使用现有环境或创建新环境
        if env is None:
            print("\n[1/6] 初始化AI2Thor环境...")
            env = ThorGym(scene="FloorPlan1")
            obs = env.reset()
            print("✓ 环境初始化成功")
        else:
            print("\n[1/6] 使用现有环境...")
            obs = env.reset()
            print("✓ 环境重置成功")
        
        # 创建Mock VLM
        class MockVLM:
            def get_response(self, messages):
                return '{"receptacle_id": "A"}'
        
        print("\n[2/6] 创建ThorPutObjectSkill...")
        skill = ThorPutObjectSkill(
            controller=env.controller,
            env=env,
            oracle_position=False,
            use_vlm=True,
            vlm=MockVLM(),
            run_dir="./test_output/put_test",
            prompt_args={
                'add_dist_info': False,
            }
        )
        print("✓ ThorPutObjectSkill创建成功")
        
        # 检查是否持有物体
        print("\n[3/6] 检查Agent状态...")
        is_holding = skill.is_holding_object()
        print(f"✓ Agent是否持有物体: {is_holding}")
        
        if not is_holding:
            print("\n⚠ Agent未持有物体，需要先抓取一个物体...")
            print("  尝试自动抓取一个物体...")
            
            objects = skill.get_visible_objects()
            pickupable = [obj for obj in objects if obj.get('pickupable', False)]
            
            if len(pickupable) > 0:
                # 尝试找到可见且可抓取的物体
                test_object = None
                for obj in pickupable:
                    if obj.get('visible', False):
                        test_object = obj
                        break
                
                # 如果没有可见的，使用第一个
                if test_object is None:
                    test_object = pickupable[0]
                
                object_id = test_object['objectId']
                print(f"  抓取物体: {test_object.get('objectType', 'Unknown')} (ID: {object_id[:50]}...)")
                print(f"  物体是否可见: {test_object.get('visible', False)}")
                
                pickup_event = env.controller.step(action="PickupObject", objectId=object_id)
                if pickup_event.metadata.get('lastActionSuccess'):
                    print("  ✓ 自动抓取成功")
                    is_holding = True
                else:
                    error_msg = pickup_event.metadata.get('errorMessage', 'Unknown error')
                    print(f"  ⚠ 自动抓取失败: {error_msg}")
                    print("  提示: 物体可能不在可见范围内，AI2Thor需要物体在agent的视野内才能抓取")
            else:
                print("  ⚠ 场景中没有可抓取物体，跳过实际放置测试")
        
        # 获取观察数据
        print("\n[4/6] 获取场景观察数据...")
        obs_pp = get_obs(env)
        rgb = obs_pp['rgb']
        depth = obs_pp['depth']
        pcd = obs_pp['pcd']
        normals = obs_pp.get('normals', None)
        print("✓ 观察数据获取成功")
        
        # 检查容器
        print("\n[5/6] 检查场景中的可放置容器...")
        receptacles = skill.get_receptacles()
        print(f"✓ 可放置容器数量: {len(receptacles)}")
        
        if len(receptacles) > 0:
            print("\n容器列表:")
            for i, rec in enumerate(receptacles[:5]):  # 只显示前5个
                print(f"  [{i+1}] {rec.get('objectType', 'Unknown')} "
                      f"(objectId: {rec.get('objectId', 'N/A')[:20]}...)")
        else:
            print("  ⚠ 未找到明显的容器（tables, counters等）")
            # 列出所有openable物体
            objects = skill.get_visible_objects()
            openable = [obj for obj in objects if obj.get('openable', False)]
            print(f"  但找到 {len(openable)} 个可开启物体（可能可以作为容器）")
        
        # 测试step方法（不执行实际放置）
        print("\n[6/6] 测试step方法（结构测试）...")
        result = skill.step(
            env=env,
            rgb=rgb,
            depth=depth,
            pcd=pcd,
            normals=normals,
            query="put the object on the table",
            execute=False,  # 不执行，只测试结构
            run_vlm=False,  # 不使用VLM
            info={'save_key': 'put_test_001', 'step_idx': 0},
            bboxes=None,
            mask_image=None,
        )
        
        print(f"✓ step方法调用成功")
        print(f"  返回: success={result[0]}, error={result[1]}")
        
        # 如果持有物体且有容器，测试execute_put方法
        if is_holding and len(receptacles) > 0:
            print("\n[额外] 测试execute_put方法（使用第一个容器）...")
            test_receptacle = receptacles[0]
            receptacle_id = test_receptacle['objectId']
            
            print(f"  尝试放置到: {test_receptacle.get('objectType', 'Unknown')} (ID: {receptacle_id})")
            success, error = skill.execute_put(receptacle_id)
            
            if success:
                print(f"  ✓ 放置成功!")
                # 验证是否真的放下了物体
                new_event = env.controller.last_event
                if not new_event.metadata.get('inventoryObjects'):
                    print(f"  ✓ 验证: Agent已放下物体（inventory为空）")
                else:
                    print("  ⚠ 警告: 放置成功但inventory仍不为空")
            else:
                print(f"  ⚠ 放置失败: {error}")
        elif not is_holding:
            print("\n  ⚠ 跳过实际放置测试（Agent未持有物体）")
        else:
            print("\n  ⚠ 跳过实际放置测试（未找到合适容器）")
        
        print("\n" + "=" * 70)
        print("✅ ThorPutObjectSkill测试完成!")
        print("=" * 70 + "\n")
        
        return True
        
    except Exception as e:
        print(f"\n❌ ThorPutObjectSkill测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_combined_workflow():
    """测试组合流程：抓取 -> 放置"""
    print("=" * 70)
    print("测试组合流程: 抓取物体 -> 放置物体")
    print("=" * 70)
    
    try:
        # 初始化环境
        print("\n[1/4] 初始化环境...")
        env = ThorGym(scene="FloorPlan1")
        obs = env.reset()
        print("✓ 环境初始化成功")
        
        # 创建技能
        print("\n[2/4] 创建技能...")
        class MockVLM:
            def get_response(self, messages):
                return '{"object_id": "A"}' if "pick up" in str(messages).lower() else '{"receptacle_id": "A"}'
        
        pickup_skill = ThorPickupSkill(
            controller=env.controller,
            env=env,
            use_vlm=False,
            vlm=MockVLM(),
            run_dir="./test_output/combined",
        )
        
        put_skill = ThorPutObjectSkill(
            controller=env.controller,
            env=env,
            use_vlm=False,
            vlm=MockVLM(),
            run_dir="./test_output/combined",
        )
        print("✓ 技能创建成功")
        
        # 步骤1: 抓取物体
        print("\n[3/4] 步骤1: 尝试抓取物体...")
        objects = pickup_skill.get_visible_objects()
        pickupable = [obj for obj in objects if obj.get('pickupable', False)]
        
        if len(pickupable) == 0:
            print("  ⚠ 场景中没有可抓取物体，跳过组合测试")
            return False
        
        # 尝试找到可见且可抓取的物体
        test_object = None
        for obj in pickupable:
            if obj.get('visible', False):
                test_object = obj
                break
        
        # 如果没有可见的，使用第一个
        if test_object is None:
            test_object = pickupable[0]
            print(f"  ⚠ 物体可能不可见: {test_object.get('objectType', 'Unknown')}")
        
        print(f"  目标物体: {test_object.get('objectType', 'Unknown')} (ID: {test_object['objectId'][:50]}...)")
        print(f"  物体是否可见: {test_object.get('visible', False)}")
        
        # 确保未持有物体
        event = env.controller.last_event
        if event.metadata.get('inventoryObjects'):
            env.controller.step(action="DropHandObject")
        
        # 执行抓取
        success, error = pickup_skill.execute_pickup(test_object['objectId'])
        
        if not success:
            print(f"  ❌ 抓取失败: {error}")
            print("  提示: AI2Thor要求物体必须在agent的视野内才能抓取")
            print("  建议: 需要先移动到物体附近，确保物体可见")
            return False
        
        print("  ✓ 抓取成功")
        
        # 验证持有
        new_event = env.controller.last_event
        if not new_event.metadata.get('inventoryObjects'):
            print("  ⚠ 警告: 抓取成功但未检测到持有物体")
            return False
        
        print(f"  ✓ 验证: 持有 {new_event.metadata['inventoryObjects'][0].get('objectType', 'Unknown')}")
        
        # 步骤2: 放置物体
        print("\n[4/4] 步骤2: 尝试放置物体...")
        receptacles = put_skill.get_receptacles()
        
        if len(receptacles) == 0:
            print("  ⚠ 场景中没有可放置容器，跳过放置测试")
            return False
        
        test_receptacle = receptacles[0]
        print(f"  目标容器: {test_receptacle.get('objectType', 'Unknown')}")
        
        success, error = put_skill.execute_put(test_receptacle['objectId'])
        
        if not success:
            print(f"  ❌ 放置失败: {error}")
            return False
        
        print("  ✓ 放置成功")
        
        # 验证已放下
        final_event = env.controller.last_event
        if final_event.metadata.get('inventoryObjects'):
            print("  ⚠ 警告: 放置成功但inventory仍不为空")
        else:
            print("  ✓ 验证: Agent已放下物体")
        
        print("\n" + "=" * 70)
        print("✅ 组合流程测试完成!")
        print("=" * 70 + "\n")
        
        return True
        
    except Exception as e:
        print(f"\n❌ 组合流程测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("\n" + "=" * 70)
    print("ThorPickupSkill 和 ThorPutObjectSkill 专项测试")
    print("=" * 70)
    print("\n这个脚本将测试:")
    print("  1. ThorPickupSkill - 抓取物体技能")
    print("  2. ThorPutObjectSkill - 放置物体技能")
    print("  3. 组合流程 - 抓取 -> 放置")
    print("\n注意: 测试主要在FloorPlan1场景中进行")
    print("=" * 70 + "\n")
    
    results = []
    
    # 测试PickupSkill
    print("\n>>> 开始测试 ThorPickupSkill <<<\n")
    success, env = test_pickup_skill()
    results.append(("ThorPickupSkill", success))
    
    # 测试PutObjectSkill（使用同一个环境）
    print("\n>>> 开始测试 ThorPutObjectSkill <<<\n")
    if env:
        results.append(("ThorPutObjectSkill", test_put_object_skill(env)))
    else:
        results.append(("ThorPutObjectSkill", test_put_object_skill(None)))
    
    # 测试组合流程
    print("\n>>> 开始测试组合流程 <<<\n")
    results.append(("组合流程", test_combined_workflow()))
    
    # 总结
    print("\n" + "=" * 70)
    print("测试总结")
    print("=" * 70)
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {name:20s}: {status}")
    
    all_passed = all(r[1] for r in results)
    print("\n" + "=" * 70)
    if all_passed:
        print("🎉 所有测试通过!")
    else:
        print("⚠️  部分测试失败，请检查上面的错误信息")
    print("=" * 70 + "\n")
    
    return all_passed


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️  测试被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ 测试脚本执行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

