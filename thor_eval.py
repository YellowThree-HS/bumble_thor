"""
Thor主程序 - 整合Skill Selector和完整任务流程
实现"去厨房取可乐放到茶几"等单层任务
"""
import os
import sys
import argparse
import copy
import numpy as np
from termcolor import colored
from easydict import EasyDict

# ==================== VLM API配置 ====================
# 在这里直接配置VLM API，无需环境变量
VLM_CONFIG = {
    "api_key": "sk-POFIOxDoTiwaGPue235e3746Cd1d475eA69013098cF5E230",
    "api_base": "https://api.gpt.ge/v1",  # 可选，如果为None则使用OpenAI默认
    "model": "gpt-4o-2024-05-13"
}
# ====================================================

# 添加bumble路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# 导入Thor相关模块
from thor_gym import ThorGym
from thor_vision_utils import get_obs as get_thor_obs
from thor_move_to import ThorMoveToSkill
from thor_pickup import ThorPickupSkill
from thor_put_object import ThorPutObjectSkill

# 导入Thor版本的SkillSelector（完全独立于ROS）
from thor_selector import ThorSkillSelector
import bumble.utils.utils as U

# GSAM延迟导入（可选）
GroundedSamWrapper = None
try:
    from bumble.tiago.prompters.wrappers import GroundedSamWrapper
except ImportError:
    print("Warning: GroundedSamWrapper not available. GSAM is not installed.")


def update_history(is_success, reason_for_failure, history_i, args):
    """
    更新历史记录
    
    Args:
        is_success: 是否成功
        reason_for_failure: 失败原因
        history_i: 历史记录
        args: 参数（用于兼容性）
    
    Returns:
        history_dict: 更新的历史字典
    """
    if history_i is None:
        history_i = {}
    
    history_dict = copy.deepcopy(history_i)
    history_dict['is_success'] = is_success
    history_dict['env_reasoning'] = reason_for_failure or ""
    history_dict['model_analysis'] = history_i.get('model_analysis', '')
    
    return history_dict


def check_task_complete(env, task_query):
    """
    简单的任务完成检测（可以根据具体任务扩展）
    
    Args:
        env: ThorGym环境
        task_query: 任务描述
    
    Returns:
        is_complete: 是否完成
        reason: 完成原因或未完成原因
    """
    # 这是一个简化版本，实际可以根据任务类型进行更复杂的检测
    # 例如：检查物体是否在目标位置、是否持有物体等
    
    # 对于"取可乐放到茶几"这样的任务，可以检查：
    # 1. 如果任务包含"放到"，检查物体是否在指定容器中
    # 2. 可以通过检查环境状态来判断
    
    # 这里暂时返回False，由用户手动确认或扩展检测逻辑
    return False, "Task completion check not implemented yet"


def main(args):
    """主函数"""
    print(colored("="*60, 'green'))
    print(colored("BUMBLE → AI2Thor 主程序启动", 'green'))
    print(colored("="*60, 'green'))
    
    # 1. 创建运行目录
    if args.run_dir is None:
        scene_name = args.scene.replace("FloorPlan", "FP")
        run_dir = f'thor_{scene_name}_{args.task_query[:20].replace(" ", "_")}'
        if args.suffix:
            run_dir = f'{run_dir}_{args.suffix}'
        run_dir = os.path.join('experiments', run_dir)
        
        # 查找下一个运行编号
        dir_ind = 0
        if os.path.exists(run_dir):
            existing_dirs = [d for d in os.listdir(run_dir) if d.startswith('run_')]
            dir_ind = len(existing_dirs)
        run_dir = os.path.join(run_dir, f'run_{dir_ind:03d}')
        args.run_dir = run_dir
    
    os.makedirs(args.run_dir, exist_ok=True)
    print(colored(f"运行目录: {args.run_dir}", 'green'))
    
    # 2. 初始化ThorGym环境
    print("\n初始化ThorGym环境...")
    env = ThorGym(scene=args.scene)
    print("✅ ThorGym初始化完成")
    
    # 3. 初始化VLM（共享给所有技能）
    print("\n初始化VLM...")
    # 使用本地的 vlms 模块，避免代理兼容性问题
    import vlms
    
    # 使用代码中定义的配置，或从环境变量获取（向后兼容）
    api_key = VLM_CONFIG.get("api_key") or os.environ.get('OPENAI_API_KEY')
    api_base = VLM_CONFIG.get("api_base")  # 可以为None使用默认
    model_name = VLM_CONFIG.get("model", "gpt-4o-2024-05-13")
    
    if not api_key:
        raise ValueError(
            "API key not found! Please set VLM_CONFIG['api_key'] in code "
            "or set OPENAI_API_KEY environment variable."
        )
    
    # 如果提供了api_base，需要构建完整的base_url
    if api_base:
        # OpenAI client的base_url应该是完整的API endpoint base
        # 例如: "https://api.gpt.ge/v1" 或 "https://api.openai.com/v1"
        base_url = api_base.rstrip('/')
        vlm = vlms.GPT4V(
            openai_api_key=api_key,
            model_name=model_name,
            base_url=base_url
        )
    else:
        vlm = vlms.GPT4V(
            openai_api_key=api_key,
            model_name=model_name
        )
    
    print(f"✅ VLM初始化完成 (API: {api_key[:8]}...{api_key[-4:]}, Model: {model_name})")
    
    # 4. 初始化GSAM（可选）
    gsam = None
    if args.run_vlm and args.use_gsam:
        print("\n初始化GSAM...")
        if 'SAM_CKPT_PATH' not in os.environ:
            print("Warning: SAM_CKPT_PATH not set, skipping GSAM initialization")
            print("Note: SkillSelector requires GSAM for object detection. Please install GSAM or use --use_gsam flag with SAM_CKPT_PATH set.")
        else:
            try:
                if GroundedSamWrapper is None:
                    print("Warning: GroundedSamWrapper not available. GSAM is not installed.")
                else:
                    gsam = GroundedSamWrapper(sam_ckpt_path=os.environ['SAM_CKPT_PATH'])
                    print("✅ GSAM初始化完成")
            except Exception as e:
                print(f"Warning: GSAM initialization failed: {e}")
                gsam = None
    else:
        print("跳过GSAM初始化（使用AI2Thor原生API）")
        print("Warning: SkillSelector typically requires GSAM for object detection.")
        print("If you encounter errors, try installing GSAM and using --use_gsam flag.")
    
    # 5. 创建Skill列表
    print("\n创建Skill列表...")
    prompt_args_skill = {
        'move_dist': 0.3,  # 移动距离（米）
    }
    
    skills = []
    skill_name2obj = {}
    skill_descs = []
    skill_names = []
    
    # 创建MoveToSkill
    if 'move' in args.skills:
        move_skill = ThorMoveToSkill(
            controller=env.controller,
            env=env,
            vlm=vlm,
            method=args.method,
            prompt_args=prompt_args_skill,
            run_dir=args.run_dir,
        )
        move_skill.set_gsam(gsam)
        skills.append(move_skill)
        skill_name2obj['move'] = move_skill
        skill_descs.append(move_skill.skill_descs)
        skill_names.append('move')
        print("  ✅ MoveToSkill")
    
    # 创建PickupSkill
    if 'pick_up_object' in args.skills:
        pickup_skill = ThorPickupSkill(
            controller=env.controller,
            env=env,
            vlm=vlm,
            method=args.method,
            run_dir=args.run_dir,
        )
        pickup_skill.set_gsam(gsam)
        skills.append(pickup_skill)
        skill_name2obj['pick_up_object'] = pickup_skill
        skill_descs.append(pickup_skill.skill_descs)
        skill_names.append('pick_up_object')
        print("  ✅ PickupSkill")
    
    # 创建PutObjectSkill
    if 'put_object' in args.skills:
        put_skill = ThorPutObjectSkill(
            controller=env.controller,
            env=env,
            vlm=vlm,
            method=args.method,
            run_dir=args.run_dir,
        )
        put_skill.set_gsam(gsam)
        skills.append(put_skill)
        skill_name2obj['put_object'] = put_skill
        skill_descs.append(put_skill.skill_descs)
        skill_names.append('put_object')
        print("  ✅ PutObjectSkill")
    
    if len(skills) == 0:
        raise ValueError("No skills selected! Please specify at least one skill.")
    
    print(f"\n✅ 共创建 {len(skills)} 个Skill")
    
    # 6. 创建SkillSelector
    print("\n创建SkillSelector...")
    prompt_args = {
        'n_vlm_evals': 0,
        'add_obj_ind': True,
        'radius_per_pixel': 0.03,
        'add_dist_info': True,
        'add_object_boundary': False,
    }
    
    selector_skill = ThorSkillSelector(
        skill_descs=skill_descs,
        skill_names=skill_names,
        run_dir=args.run_dir,
        prompt_args=prompt_args,
        add_histories=args.add_selection_history,
        reasoner_type='model',
        controller=env.controller,
        env=env,
        vlm=vlm,
        method=args.method,
    )
    selector_skill.set_gsam(gsam)
    print("✅ SkillSelector创建完成")
    
    # 7. 创建输出目录
    ss_dir = os.path.join(args.run_dir, 'screenshots')
    os.makedirs(ss_dir, exist_ok=True)
    
    # 8. 保存配置
    config = EasyDict(args.__dict__)
    U.save_yaml(config, os.path.join(args.run_dir, 'config.yaml'))
    
    # 9. 初始化历史记录
    skill_histories = {
        'selection': [],
        'move': [],
        'pick_up_object': [],
        'put_object': [],
    }
    
    # 10. 主循环
    print("\n" + colored("="*60, 'cyan'))
    print(colored(f"开始执行任务: {args.task_query}", 'cyan'))
    print(colored("="*60, 'cyan'))
    
    task_query = args.task_query
    
    for select_ind in range(args.n_skill_selection):
        print(f"\n{'='*60}")
        print(colored(f"Step {select_ind + 1}/{args.n_skill_selection}", 'yellow'))
        print(f"{'='*60}")
        
        # 10.1 重置环境（可选，根据需求）
        # 对于单层任务，通常不需要重置
        
        # 10.2 获取观察
        obs_pp = get_thor_obs(env, return_normal=False)
        rgb = obs_pp['rgb']
        depth = obs_pp['depth']
        cam_intr = obs_pp['cam_intr']
        cam_extr = obs_pp['cam_extr']
        pcd = obs_pp['pcd']
        normals = obs_pp['normals']
        
        # 保存截图
        U.save_image(rgb, os.path.join(ss_dir, f'rgb_step_{select_ind:03d}.png'))
        
        # 10.3 Skill选择
        print(colored("\n[Skill Selection]", 'magenta'))
        save_key = f'step_{select_ind:03d}'
        
        # 检查agent是否持有物体
        event = env.controller.last_event
        inventory = event.metadata.get('inventoryObjects', [])
        is_holding_object = len(inventory) > 0
        held_object_info = None
        if is_holding_object:
            held_obj = inventory[0]
            held_object_info = {
                'objectType': held_obj.get('objectType', 'Unknown'),
                'objectId': held_obj.get('objectId', 'Unknown'),
            }
            print(colored(f"Agent当前持有物体: {held_object_info['objectType']}", 'yellow'))
        
        info = {
            'step_idx': select_ind,
            'cam_intr': cam_intr,
            'cam_extr': cam_extr,
            'save_key': save_key,
            'floor_num': 1,  # AI2Thor单层场景默认floor_num=1
            'add_obj_ind': True,
            'is_holding_object': is_holding_object,
            'held_object_info': held_object_info,
        }
        
        is_success, selection_error, selection_history, selection_return_info = \
            selector_skill.step(
                env=env,
                rgb=rgb,
                depth=depth,
                pcd=pcd,
                normals=normals,
                query=task_query,
                run_vlm=args.run_vlm,
                info=info,
                history=skill_histories['selection'] if args.add_selection_history else None,
            )
        
        # 更新选择历史
        history_i = update_history(
            is_success=is_success,
            reason_for_failure=selection_error,
            history_i=selection_history,
            args=args
        )
        skill_histories['selection'].append(history_i)
        
        if not is_success:
            print(colored(f"Skill选择失败: {selection_error}", 'red'))
            if args.continue_on_error:
                continue
            else:
                break
        
        skill_name = selection_return_info['skill_name']
        subtask = selection_return_info['subtask']
        
        print(colored(f"选择技能: {skill_name}", 'green'))
        print(colored(f"子任务: {subtask}", 'green'))
        
        if skill_name not in skill_name2obj:
            print(colored(f"错误: 技能 '{skill_name}' 未找到!", 'red'))
            break
        
        # 10.4 Skill执行
        print(colored(f"\n[Skill Execution: {skill_name}]", 'magenta'))
        
        # 重新获取观察（可选，或复用之前的）
        obs_pp = get_thor_obs(env, return_normal=False)
        rgb = obs_pp['rgb']
        depth = obs_pp['depth']
        pcd = obs_pp['pcd']
        normals = obs_pp['normals']
        
        common_args = {
            'env': env,
            'rgb': rgb,
            'depth': depth,
            'pcd': pcd,
            'normals': normals,
            'info': info,
            'query': subtask,
            'execute': args.exec,
            'run_vlm': args.run_vlm,
        }
        
        # 根据技能类型执行
        skill_obj = skill_name2obj[skill_name]
        
        if skill_name == 'move':
            is_success, reason_for_failure, history, return_info = \
                skill_obj.step(
                    **common_args,
                    debug=False,
                    mask_image=selection_return_info.get('mask_image'),
                    bboxes=selection_return_info.get('bboxes'),
                )
        elif skill_name == 'pick_up_object':
            is_success, reason_for_failure, history, return_info = \
                skill_obj.step(
                    **common_args,
                    debug=args.debug,
                    mask_image=selection_return_info.get('mask_image'),
                    bboxes=selection_return_info.get('bboxes'),
                )
        elif skill_name == 'put_object':
            is_success, reason_for_failure, history, return_info = \
                skill_obj.step(
                    **common_args,
                    debug=args.debug,
                    mask_image=selection_return_info.get('mask_image'),
                    bboxes=selection_return_info.get('bboxes'),
                )
        else:
            print(colored(f"警告: 技能 '{skill_name}' 的执行逻辑未实现", 'yellow'))
            is_success = False
            reason_for_failure = f"Skill execution not implemented for {skill_name}"
            history = None
            return_info = {}
        
        # 更新技能历史
        if skill_name in skill_histories:
            skill_histories[skill_name].append(update_history(
                is_success=is_success,
                reason_for_failure=reason_for_failure,
                history_i=history,
                args=args
            ))
        
        if is_success:
            print(colored(f"✅ 技能执行成功", 'green'))
        else:
            print(colored(f"❌ 技能执行失败: {reason_for_failure}", 'red'))
        
        # 10.5 检查任务完成
        is_complete, complete_reason = check_task_complete(env, task_query)
        if is_complete:
            print(colored("\n" + "="*60, 'green'))
            print(colored(f"任务完成: {complete_reason}", 'green'))
            print(colored("="*60, 'green'))
            break
        
        # 10.6 用户交互（可选）
        if args.interactive:
            user_input = input("\n按Enter继续，或输入'q'退出: ")
            if user_input.lower() == 'q':
                print("用户退出")
                break
    
    print("\n" + colored("="*60, 'blue'))
    print(colored("任务执行完成", 'blue'))
    print(colored(f"运行目录: {args.run_dir}", 'blue'))
    print(colored("="*60, 'blue'))
    
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='BUMBLE → AI2Thor 主程序',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # 任务相关
    parser.add_argument('--task_query', type=str, required=True,
                        help='任务描述（例如："去厨房取可乐放到茶几"）')
    parser.add_argument('--scene', type=str, default='FloorPlan1',
                        help='AI2Thor场景名称')
    
    # Skill相关
    parser.add_argument('--skills', type=str, nargs='+',
                        default=['move', 'pick_up_object', 'put_object'],
                        choices=['move', 'pick_up_object', 'put_object'],
                        help='要使用的技能列表')
    
    # VLM相关
    parser.add_argument('--run_vlm', action='store_true',
                        help='使用VLM进行推理（否则需要oracle模式）')
    parser.add_argument('--method', type=str, default='ours',
                        choices=['ours', 'llm_baseline', 'ours_no_markers'],
                        help='方法类型')
    
    # GSAM相关
    parser.add_argument('--use_gsam', action='store_true',
                        help='使用GSAM进行物体检测（否则使用AI2Thor原生API）')
    
    # 执行相关
    parser.add_argument('--exec', action='store_true', default=True,
                        help='实际执行动作（而非仅模拟）')
    parser.add_argument('--n_skill_selection', type=int, default=30,
                        help='最大技能选择次数')
    
    # 历史相关
    parser.add_argument('--add_selection_history', action='store_true',
                        help='添加选择历史（短期记忆）')
    
    # 调试相关
    parser.add_argument('--debug', action='store_true',
                        help='调试模式')
    parser.add_argument('--continue_on_error', action='store_true',
                        help='出错时继续执行（而非退出）')
    parser.add_argument('--interactive', action='store_true',
                        help='交互模式（每步等待用户输入）')
    
    # 输出相关
    parser.add_argument('--run_dir', type=str, default=None,
                        help='运行目录（默认自动生成）')
    parser.add_argument('--suffix', type=str, default=None,
                        help='运行目录后缀')
    
    args = parser.parse_args()
    
    # 验证参数
    if not args.run_vlm:
        print("错误: 必须使用 --run_vlm 标志（目前不支持oracle模式）")
        print("使用方法: python thor_eval.py --task_query '任务描述' --run_vlm [其他选项]")
        sys.exit(1)
    
    try:
        main(args)
    except KeyboardInterrupt:
        print("\n\n用户中断")
    except Exception as e:
        import traceback
        print("\n\n发生错误:")
        print(traceback.format_exc())
        raise

