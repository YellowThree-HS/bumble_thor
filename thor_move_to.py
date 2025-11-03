"""
Thor MoveToSkill - 完全独立于ROS的移动技能
实现BUMBLE MoveToSkill的核心功能，但使用AI2Thor API
"""
import sys
import os
import copy
import numpy as np

# 先导入thor_base（完全无ROS依赖）
from thor_base import ThorSkillBase

# 添加bumble路径以便导入工具函数和提示词函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import bumble.utils.utils as U
from bumble.tiago.prompters.direction import prompt_move_img
from bumble.tiago.prompters.object_bbox import bbox_prompt_img

# 复制提示词生成函数（避免导入ROS依赖的move_to模块）
def make_prompt(query, info, llm_baseline_info=None, method="ours", histories=None, **kwargs):
    '''
    The below instructions are used to prompt the model for skill parameter prediction and not skill selection.
    query: str is the main (sub)task description
    info: dictionary of information required to prompt the model
    '''
    add_dist_info = False
    bbox_ind2dist = None
    if info.get('add_dist_info', False) == True:
        add_dist_info = True
        obj_bbox_list = info.get('obj_bbox_list', [])
        bbox_id2dist = info.get('bbox_id2dist', {})
        bbox_ind2dist = [(bbox.obj_id if hasattr(bbox, 'obj_id') else bbox[0], 
                         bbox.dist2robot if hasattr(bbox, 'dist2robot') else bbox_id2dist.get(bbox[0] if hasattr(bbox, '__getitem__') else str(bbox), 0))
                        for bbox in obj_bbox_list]
    
    if method == "ours":
        visual_instructions = [
            "the image",
            "the direction of the image",
            "The forward direction is moving in the direction of the image (towards the top of the image), and backward is moving in the opposite direction. The left direction is moving to the left of the image, and right is moving to the right of the image. The robot uses its left arm to grab objects and can easily grasp objects on the left side of the image. If the robot moves right, the object will move to the left side of the image. If the robot moves left, the objects will move to the right side of the image. If the robot moves forward, the objects in the front will be closer and move to bottom of the image. If the robot moves backward, the objects in the front will move farther away from the robot, towards the top of the image. Each object is marked with an object id, example, 'B'. Along with it, the image is marked with directions indicating left, forward, and right directions to help you decide the direction.",
            "describe the scene and each object id. Then,",
            "Make use of the markers (F,L,R) to guide your answer. ",
        ]
    elif method == "llm_baseline":
        visual_instructions = [
            "a description",
            "forward",
            "The forward direction is moving toward the objects on the scene, and backward is moving away from the objects on the scene. The left direction is moving to the left of the scene, and right is moving to the right of the scene. The robot uses its left arm to grab objects and can easily grasp objects on the left side of the scene. If the robot moves right, the object will move to the left side of the scene. If the robot moves left, the objects will move to the right side of the scene. If the robot moves forward, the objects in the front will be closer. If the robot moves backward, the objects in the front of the scene will move farther away from the robot.",
            "",
            "",
        ]
    elif method == "ours_no_markers":
        visual_instructions = [
            "the image",
            "the direction of the image",
            "The forward direction is moving in the direction of the image (towards the top of the image), and backward is moving in the opposite direction. The left direction is moving to the left of the image, and right is moving to the right of the image. The robot uses its left arm to grab objects and can easily grasp objects on the left side of the image. If the robot moves right, the object will move to the left side of the image. If the robot moves left, the objects will move to the right side of the image. If the robot moves forward, the objects in the front will be closer and move to bottom of the image. If the robot moves backward, the objects in the front will move farther away from the robot, towards the top of the image.",
            "describe the scene. Then,",
            "",
        ]
    else:
        raise NotImplementedError

    instructions = f"""
INSTRUCTIONS:
You are tasked to predict the direction in which the robot must move or rotate to complete the task. You are provided with {visual_instructions[0]} of the scene, and a description of the task. The robot is currently facing {visual_instructions[1]}. The robot can move in ONE of six directions: 
- 'forward', 'backward', 'left', 'right' to move by {info['move_dist']} meters
- 'rotate_left', 'rotate_right' to rotate the camera view by 90 degrees to see objects in different directions

IMPORTANT: Use 'rotate_left' or 'rotate_right' when you need to explore the scene and find objects that are not currently visible in the camera view. If the task mentions an object (like "apple") that is not visible in the current image, you should first rotate to find it. {visual_instructions[2]}

You are a five-time world champion in this game. Output only one of the directions: forward, backward, left, right, rotate_left, or rotate_right. Do NOT leave it empty. First, summarize all the errors made in previous predictions if provided. Then, {visual_instructions[3]}describe the effect of the robot moving/rotating in each direction. {visual_instructions[4]}Then, select the direction that can best help complete the task of reaching near the object of interest. Finally, provide the direction in a valid JSON of this format:
{{"direction_to_move": ""}}
""".strip()
    if add_dist_info:
        instructions += f"""\n
Below is provided the distances to the objects in the scene. Use this information to decide how far the robot is from the desired object."""
        for obj_id, dist in bbox_ind2dist:
            instructions += f"""
- Object id {obj_id} is {dist:.2f} metres from the robot."""
        instructions += f"""\n"""

    if llm_baseline_info:
        instructions += f"""\n
SCENE DESCRIPTION:
{llm_baseline_info['im_scene_desc']}
OBJECT ID DESCRIPTIONS:
{llm_baseline_info['obj_descs']}
"""
    task_prompt = f"""\nTASK DESCRIPTION: {query}"""
    task_prompt += f"""\n
ANSWER: Let's think step by step.""".strip()
    return instructions, task_prompt

def make_history_prompt(history, _type='failure'):
    instructions = f"""
Below is some of the prediction history that can help you understand the mistakes and successful predictions made in the past. Pay close attention to the mistakes made in the past and try to avoid them in the current prediction. Summarize each of prediction failures in the past. Based on the history, improve your prediction. Note that the object ids are marked differently in each image.
PREDICTION HISTORY:
"""
    history_desc = []
    history_model_analysis = []
    for ind, msg in enumerate(history):
        if ('model_analysis' not in msg) or (msg['model_analysis'] == '') or (msg['model_analysis'] is None):
            msg['model_analysis'] = 'The prediction was accurate for successful task completion.'
        example_desc = f"""\n
Example {ind+1}:
- Task Query: {msg['query']}
- Answer: {msg['text_direction']}
""".strip()
        history_desc.append(example_desc)
        history_model_analysis.append(msg['model_analysis'])
    return instructions, history_desc, history_model_analysis


class ThorMoveToSkill(ThorSkillBase):
    """
    AI2Thor版本的MoveToSkill
    
    完全独立于ROS，使用AI2Thor的移动API
    """
    
    def __init__(self, controller=None, env=None, oracle_action=False, 
                 debug=False, run_dir=None, prompt_args=None, add_histories=False,
                 vlm=None, method="ours", *args, **kwargs):
        """
        Args:
            controller: AI2Thor Controller实例
            env: ThorGym环境实例
            oracle_action: 是否使用手动输入方向（用于测试）
            debug: 调试模式
            run_dir: 运行目录（用于保存输出）
            prompt_args: 提示词参数
            add_histories: 是否添加历史记录
            vlm: VLM实例（可选）
            method: 方法类型
        """
        super().__init__(vlm=vlm, controller=controller, env=env, method=method)
        
        self.move_length = 0.3  # 30 cm
        self.oracle_action = oracle_action
        self.debug = debug
        
        # 历史记录
        self.history_list = None
        if add_histories:
            import pickle
            import bumble
            base_dir = os.path.join(bumble.__path__[0], 'long_term_mem', 'move_base')
            history_eval_dirs = [
                os.path.join(base_dir, 'eval_id001.pkl'),
                os.path.join(base_dir, 'eval_id000.pkl'),
                os.path.join(base_dir, 'eval_id003.pkl')
            ]
            history_list = []
            for hist_eval_dir in history_eval_dirs:
                _history_all_path = hist_eval_dir
                if os.path.exists(_history_all_path):
                    _history_list = pickle.load(open(_history_all_path, 'rb'))
                    if not isinstance(_history_list, list):
                        _history_list = [_history_list]
                    _history_list = [h for h in _history_list if not h['is_success']]
                    history_list.extend(_history_list[:1])
            self.history_list = history_list
            if history_list:
                print(f"Loaded {len(history_list)} failed samples.")
        
        # 提示词参数
        if prompt_args is None:
            prompt_args = {}
        
        self.vis_dir = os.path.join(run_dir, 'move_to') if run_dir else './output/move_to'
        os.makedirs(self.vis_dir, exist_ok=True)
        
        self.add_obj_id = prompt_args.get('add_obj_id', True)
        arrow_length_per_pixel = prompt_args.get('arrow_length_per_pixel', 0.15)
        radius_per_pixel = prompt_args.get('radius_per_pixel', 0.04)
        
        if self.method != "ours":
            plot_direction = False
        else:
            plot_direction = prompt_args.get('plot_direction', True)
        
        self.add_dist_info = prompt_args.get('add_dist_info', True)
        self.prompt_args = {
            "add_arrows": prompt_args.get('add_arrows', True),
            "color": (0, 0, 0),
            "mix_alpha": 0.6,
            'thickness': 2,
            'rgb_scale': 255,
            'plot_dist_factor': prompt_args.get('plot_dist_factor', 1.0),
            'add_dist_info': self.add_dist_info,
            'rotate_dist': 0.3,
            'radius_per_pixel': radius_per_pixel,
            'arrow_length_per_pixel': arrow_length_per_pixel,
            'add_object_boundary': prompt_args.get('add_object_boundary', False),
            'plot_direction': plot_direction,
        }
        
        self.skill_name = "move"
        self.skill_descs = f"""
skill_name: move
arguments: direction
description: Moves or rotates the robot base. The direction can be 'forward', 'backward', 'left', 'right' to move by {self.move_length} meters, or 'rotate_left', 'rotate_right' to rotate the camera view by 90 degrees to explore the scene. Use rotation when you need to see objects in different directions that are not currently visible. This skill should only be used to adjust the base of the robot within few meters and not for long distance navigation.
""".strip()
    
    def get_param_from_response(self, response, info):
        """从VLM响应中提取方向参数"""
        return_info = {}
        return_info['response'] = response
        direction = None
        error_list = []
        
        valid_directions = ['forward', 'backward', 'left', 'right', 'rotate_left', 'rotate_right']
        
        try:
            direction = U.extract_json(response, 'direction_to_move')
            print(f"Direction: {direction}")
            if direction is None or direction.lower() not in valid_directions:
                error = f'Invalid direction. Please provide one of the following directions: {", ".join(valid_directions)}.'
                error_list.append(error)
                direction = None
            else:
                # 规范化方向（转小写）
                direction = direction.lower()
        except Exception as e:
            print(f"Error: {e}")
            error = 'Invalid response format. Please provide the direction in a valid JSON format.'
            error_list.append(error)
            direction = None
        
        return_info['model_out'] = direction
        return_info['error_list'] = error_list
        return direction, return_info
    
    def execute_move(self, direction):
        """
        使用AI2Thor执行移动或旋转动作
        
        Args:
            direction: 'forward', 'backward', 'left', 'right', 'rotate_left', 'rotate_right'
        
        Returns:
            success: bool - 移动是否成功
            error: str or None - 错误信息
        """
        if self.controller is None:
            return False, "Controller not initialized"
        
        # 根据方向选择AI2Thor动作
        action_map = {
            'forward': 'MoveAhead',
            'backward': 'MoveBack',
            'left': 'MoveLeft',
            'right': 'MoveRight',
            'rotate_left': 'RotateLeft',
            'rotate_right': 'RotateRight',
        }
        
        if direction.lower() not in action_map:
            return False, f"Invalid direction: {direction}. Valid directions: {list(action_map.keys())}"
        
        action = action_map[direction.lower()]
        
        # 执行AI2Thor动作
        print(f"Executing AI2Thor action: {action} (direction: {direction})")
        event = self.controller.step(action=action)
        success = event.metadata.get('lastActionSuccess', False)
        
        if success:
            action_type = "Rotated" if "rotate" in direction.lower() else "Moved"
            print(f"{action_type} {direction} succeeded")
            import time
            time.sleep(0.5)  # 模拟移动延迟
            return True, None
        else:
            error_msg = event.metadata.get('errorMessage', 'Unknown error')
            print(f"Action {direction} failed: {error_msg}")
            return False, error_msg
    
    def step(self, env, rgb, depth, pcd, normals, query, execute=True, run_vlm=True,
             info=None, history=None, bboxes=None, mask_image=None, **kwargs):
        """
        执行移动技能
        
        Args:
            env: ThorGym环境（用于兼容性，实际使用self.controller）
            rgb: RGB图像
            depth: 深度图
            pcd: 点云
            normals: 法向量
            query: 任务查询
            execute: 是否执行移动
            run_vlm: 是否使用VLM推理
            info: 信息字典
            history: 历史记录
            bboxes: 边界框列表
            mask_image: 掩码图像
        
        Returns:
            (success, error, capture_history, return_info)
        """
        print("ThorMoveToSkill: Processing move request")
        
        if info is None:
            info = {'save_key': 'default'}
        
        text_direction = ''
        return_info = {}
        
        # Oracle模式：手动输入方向
        if self.oracle_action:
            direction = input("Enter the direction (F, B, L, R): ")
            if direction == 'F':
                text_direction = 'forward'
            elif direction == 'B':
                text_direction = 'backward'
            elif direction == 'L':
                text_direction = 'left'
            elif direction == 'R':
                text_direction = 'right'
            else:
                return self.on_failure(
                    reason_for_failure="Invalid direction input",
                    reset_required=False,
                    capture_history={},
                    return_info={},
                )
        
        # VLM推理模式
        elif run_vlm:
            # 添加历史记录（如果需要）
            if self.history_list and history is None:
                history = []
            if self.history_list:
                history = history or []
                history.extend(self.history_list)
            
            info_cp = copy.deepcopy(info)
            prompt_rgb = rgb.copy()
            img_size = min(rgb.shape[0], rgb.shape[1])
            
            # 添加物体标注（如果需要）
            if self.add_obj_id:
                gsam_query = ['all objects']
                if (bboxes is None) or (mask_image is None):
                    bboxes, mask_image = self.get_object_bboxes(rgb, query=gsam_query)
                
                if len(bboxes) == 0:
                    error = "No objects found in the scene."
                    return self.on_failure(
                        reason_for_failure=error,
                        reset_required=False,
                        capture_history={},
                        return_info={},
                    )
                
                # 计算距离
                bbox_id2dist = {}
                for bbox in bboxes:
                    center = (bbox[1] + bbox[3]) // 2, (bbox[2] + bbox[4]) // 2
                    # 确保坐标在有效范围内
                    if pcd is not None and len(pcd.shape) == 3:
                        center_y, center_x = center[1], center[0]
                        if (center_y < pcd.shape[0] and center_x < pcd.shape[1] and 
                            center_y >= 0 and center_x >= 0):
                            pos_wrt_base = pcd[center_y, center_x]
                            if not np.any(np.isnan(pos_wrt_base)):
                                dist = np.linalg.norm(pos_wrt_base[:2])
                                bbox_id2dist[bbox[0]] = dist
                            else:
                                bbox_id2dist[bbox[0]] = 0.0
                        else:
                            bbox_id2dist[bbox[0]] = 0.0
                    else:
                        bbox_id2dist[bbox[0]] = 0.0
                
                info_cp.update({
                    'bbox_ignore_ids': [0],
                    'bbox_id2dist': bbox_id2dist,
                })
                
                # 生成标注图像
                prompt_args = copy.deepcopy(self.prompt_args)
                prompt_args.update({
                    'radius': int(img_size * 0.03),
                    'fontsize': int(img_size * 30 * 0.03),
                    'start_point': (rgb.shape[1]//2, rgb.shape[0] - 20),
                })
                info_cp.update({'add_dist_info': self.add_dist_info})
                
                prompt_rgb, obj_bbox_list = bbox_prompt_img(
                    im=rgb.copy(),
                    info=info_cp,
                    bboxes=bboxes,
                    prompt_args=prompt_args,
                )
                info_cp['obj_bbox_list'] = obj_bbox_list
            
            # 添加方向标注
            info_cp['plot_robot_pos'] = np.asarray([0.0, 0.0, 0.0])
            info_cp['plot_robot_ori'] = np.asarray([0.0, 0.0, 0.0, 1.0])
            info_cp['skill_type'] = 'move'
            info_cp['move_dist'] = self.move_length
            
            self.prompt_args.update({
                'radius': int(img_size * self.prompt_args['radius_per_pixel']),
                'fontsize': int(img_size * 30 * self.prompt_args['radius_per_pixel']),
                'start_point': (rgb.shape[1]//2, rgb.shape[0] - 20),
                'arrow_length': int(self.prompt_args['arrow_length_per_pixel'] * img_size),
            })
            
            if self.prompt_args['plot_direction']:
                prompt_rgb = prompt_move_img(
                    im=prompt_rgb,
                    prompt_args=self.prompt_args,
                    info=info_cp,
                )
            
            U.save_image(prompt_rgb, os.path.join(self.vis_dir, f'prompt_{info["save_key"]}.png'))
            
            # 调用VLM
            encoded_image = U.encode_image(prompt_rgb)
            history_msgs = None
            if (history is not None) and (len(history) > 0):
                history_msgs = self.create_history_msgs(
                    history,
                    func=make_history_prompt,
                    func_kwargs={},
                )
            
            response = self.vlm_runner(
                encoded_image=encoded_image,
                history_msgs=history_msgs,
                make_prompt_func=make_prompt,
                make_prompt_func_kwargs={
                    'query': query,
                    'info': info_cp,
                    'method': self.method,
                },
            )
            
            text_direction, return_info = self.get_param_from_response(response, info_cp)
        
        # 执行移动
        if execute and text_direction:
            success, error = self.execute_move(text_direction)
            
            capture_history = {
                'image': prompt_rgb if run_vlm else rgb,
                'query': query,
                'model_response': text_direction,
                'full_response': response if run_vlm else '',
                'text_direction': text_direction,
                'model_analysis': '',
            }
            
            self.save_model_output(
                rgb=prompt_rgb if run_vlm else rgb,
                response=response if run_vlm else '',
                subtitles=[f'Task Query: {query}', f'Direction: {text_direction}'],
                img_file=os.path.join(self.vis_dir, f'output_{info["save_key"]}.png'),
            )
            
            if not success:
                return self.on_failure(
                    reason_for_failure=error or "Move action failed",
                    reset_required=False,
                    capture_history=capture_history,
                    return_info=return_info,
                )
            
            return self.on_success(
                capture_history=capture_history,
                return_info=return_info,
            )
        
        # 如果只是推理不执行，或者没有方向
        if not text_direction:
            return self.on_failure(
                reason_for_failure="No direction specified",
                reset_required=False,
                capture_history={'image': rgb, 'query': query},
                return_info=return_info,
            )
        
        return self.on_success(
            capture_history={
                'image': prompt_rgb if run_vlm else rgb,
                'query': query,
                'model_response': text_direction,
                'text_direction': text_direction,
            },
            return_info=return_info,
        )
