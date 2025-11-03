"""
Thor PutObjectSkill - 完全独立于ROS的放置技能
实现BUMBLE PutObjectSkill的核心功能，但使用AI2Thor API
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
from bumble.tiago.prompters.object_bbox import bbox_prompt_img


def make_prompt(query, info, llm_baseline_info=None, method="ours"):
    '''
    放置物体的提示词生成函数
    query: str is the main (sub)task description
    info: dictionary of information required to prompt the model
    '''
    if method == "ours":
        visual_instructions = [
            "the image of the scene marked with receptacle id",
            "image",
            "The receptacle_id is the character marked in circle next to the receptacle. ",
            "describe all the receptacles in the scene. Then, ",
            " id"
        ]
    elif method == "llm_baseline":
        visual_instructions = [
            "a description of the scene, a description of the receptacles by their id",
            "receptacle descriptions",
            "",
            "",
            " id",
        ]
    elif method == "ours_no_markers":
        visual_instructions = [
            "the image of the scene",
            "image",
            "",
            "describe all the receptacles in the scene. Then, ",
            "",
        ]
    else:
        raise NotImplementedError
    
    instructions = f"""
INSTRUCTIONS:
You are tasked to predict the receptacle{visual_instructions[4]} that the robot must place the object on/in to complete the task. You are provided with {visual_instructions[0]}, and the task of the robot. You can ONLY select the receptacle{visual_instructions[4]} present in the {visual_instructions[1]}. The receptacle{visual_instructions[4]}s are NOT serially ordered.

IMPORTANT:
- Pay close attention to the task description. If the task mentions a specific type of receptacle (e.g., "bowl", "plate", "table"), you MUST select that type of receptacle, not other types like drawers, cabinets, or closed containers.
- Prefer open receptacles (like bowls, plates, tables) over closed containers (like drawers, cabinets) unless the task specifically requires placing in a closed container.
- If you see multiple receptacles of the same type mentioned in the task, select the one that best matches the task description.

You are a five-time world champion in this game. Output only one receptacle{visual_instructions[4]}, do NOT leave it empty. {visual_instructions[2]}First, {visual_instructions[3]}give a short analysis of how you would chose the receptacle, considering the task requirements and receptacle types. Then, select receptacle that must be used to place the object to complete the task. Finally, provide the receptacle{visual_instructions[4]} that must be used in a valid JSON of this format:
{{"receptacle_id": ""}}
"""

    if llm_baseline_info:
        instructions += f"""\n
SCENE DESCRIPTION:
{llm_baseline_info['im_scene_desc']}
RECEPTACLE ID DESCRIPTIONS:
{llm_baseline_info['obj_descs']}"""

    task_prompt = f"""\nTASK DESCRIPTION: {query}"""
    task_prompt += f"""
ANSWER: Let's think step by step.""".strip()
    return instructions, task_prompt


class ThorPutObjectSkill(ThorSkillBase):
    """
    AI2Thor版本的PutObjectSkill
    
    完全独立于ROS，使用AI2Thor的PutObject API
    """
    
    def __init__(self, controller=None, env=None, oracle_position=False, 
                 use_vlm=True, debug=False, run_dir=None, prompt_args=None,
                 vlm=None, method="ours", *args, **kwargs):
        """
        Args:
            controller: AI2Thor Controller实例
            env: ThorGym环境实例
            oracle_position: 是否使用手动输入容器ID（用于测试）
            use_vlm: 是否使用VLM推理
            debug: 调试模式
            run_dir: 运行目录（用于保存输出）
            prompt_args: 提示词参数
            vlm: VLM实例（可选）
            method: 方法类型
        """
        super().__init__(vlm=vlm, controller=controller, env=env, method=method)
        
        self.oracle_position = oracle_position
        self.use_vlm = use_vlm
        self.debug = debug
        
        if prompt_args is None:
            prompt_args = {}
        
        self.vis_dir = os.path.join(run_dir, 'put_object') if run_dir else './output/put_object'
        os.makedirs(self.vis_dir, exist_ok=True)
        
        radius_per_pixel = prompt_args.get('radius_per_pixel', 0.03)
        self.prompt_args = {
            "color": (0, 0, 0),
            "mix_alpha": 0.6,
            'thickness': 2,
            'rgb_scale': 255,
            'add_object_boundary': prompt_args.pop('add_object_boundary', False),
            'add_dist_info': prompt_args.pop('add_dist_info', False),
            'add_arrows_for_path': prompt_args.pop('add_arrows_for_path', False),
            'radius_per_pixel': radius_per_pixel,
        }
        
        self.skill_name = "put_object"
        self.skill_descs = f"""
skill_name: {self.skill_name}
arguments: receptacle_of_interest
description: put_object skill places the object currently held by the robot into the receptacle specified in the argument receptacle_of_interest. The put_object skill can only place objects into receptacles within the reach of the robot and does not control the robot base.
""".strip()
    
    def is_holding_object(self):
        """检查agent是否持有物体"""
        if self.controller is None:
            return False
        event = self.controller.last_event
        inventory = event.metadata.get('inventoryObjects', [])
        return len(inventory) > 0
    
    def get_receptacles(self):
        """获取场景中所有可放置的容器"""
        if self.controller is None:
            return []
        
        objects = self.get_visible_objects()
        # 过滤出可放置的容器
        receptacles = []
        for obj in objects:
            obj_type = obj.get('objectType', '').lower()
            
            # AI2Thor中，receptacle属性表示物体可以作为容器
            # 如果没有receptacle属性，但objectType包含常见容器关键词，也应该包含
            is_receptacle = obj.get('receptacle', False)
            
            # 常见的容器类型（即使没有receptacle属性也应该包含）
            container_keywords = ['table', 'counter', 'sink', 'cabinet', 
                                 'shelf', 'bowl', 'plate', 'microwave', 
                                 'refrigerator', 'drawer', 'sofa', 'chair',
                                 'desk', 'nightstand', 'dresser', 'coffeetable']
            
            # 如果物体有receptacle属性，或者是常见的容器类型，或者可以打开
            if (is_receptacle or 
                any(keyword in obj_type for keyword in container_keywords) or
                obj.get('openable', False)):
                receptacles.append(obj)
        
        # 如果没有找到任何容器，使用所有可见物体作为备选（放宽限制）
        # AI2Thor中大多数物体都可以作为receptacle
        if len(receptacles) == 0:
            print("Warning: No specific receptacles found, using all visible objects")
            receptacles = objects
        
        return receptacles
    
    def get_param_from_response(self, response, obj_bbox_list, execute=True):
        """
        从VLM响应中提取容器ID参数
        
        Args:
            response: VLM响应文本
            obj_bbox_list: 容器边界框列表
            execute: 是否执行（如果False，只返回ID不验证）
        
        Returns:
            (receptacle_id, return_info): 容器ID（字符）和返回信息
        """
        return_info = {}
        return_info['response'] = response
        return_info['error_list'] = []
        receptacle_id = ''
        
        try:
            receptacle_id = U.extract_json(response, 'receptacle_id')
            print(f"Extracted receptacle ID: {receptacle_id}")
        except Exception as e:
            print(f"Error extracting receptacle_id: {e}")
            error = 'Invalid response format. Please provide the receptacle_id in a valid JSON format.'
            return_info['error_list'].append(error)
            receptacle_id = ''
        
        return_info['receptacle_id'] = receptacle_id
        
        # 验证receptacle_id是否在场景中
        bbox_selected = [bbox for bbox in obj_bbox_list if bbox.obj_id.lower() == receptacle_id.lower()]
        if len(bbox_selected) == 0:
            error = f"Receptacle id {receptacle_id} not found in the scene."
            return_info['error_list'].append(error)
            return None, return_info
        
        if not execute:
            return receptacle_id, return_info
        
        # 保存bbox信息
        bbox = bbox_selected[0].bbox
        return_info['bbox'] = bbox
        coord = (int((bbox[1]+bbox[3])/2.0), int((bbox[2]+bbox[4])/2.0))
        return_info['coord'] = coord
        
        return receptacle_id, return_info
    
    def execute_put(self, objectId):
        """
        使用AI2Thor执行放置动作
        
        Args:
            objectId: AI2Thor的objectId（字符串，如'Bowl_xxx'）
        
        Returns:
            success: bool - 放置是否成功
            error: str or None - 错误信息
        """
        if self.controller is None:
            return False, "Controller not initialized"
        
        # 检查是否持有物体
        if not self.is_holding_object():
            return False, "Agent is not holding any object"
        
        # 验证容器是否可见
        objects = self.get_visible_objects()
        target_obj = None
        for obj in objects:
            if obj.get('objectId') == objectId:
                target_obj = obj
                break
        
        if target_obj is None:
            return False, f"Receptacle '{objectId}' not found in visible objects. It may not be in the current view."
        
        # 如果容器可以打开但当前是关闭的，先尝试打开它
        if target_obj.get('openable', False):
            is_open = target_obj.get('isOpen', False)
            if not is_open:
                print(f"Receptacle {objectId} ({target_obj.get('objectType', 'Unknown')}) is closed, attempting to open...")
                open_event = self.controller.step(action="OpenObject", objectId=objectId)
                if open_event.metadata.get('lastActionSuccess', False):
                    print(f"Successfully opened {objectId}")
                    # 更新target_obj状态
                    for obj in self.get_visible_objects():
                        if obj.get('objectId') == objectId:
                            target_obj = obj
                            break
                else:
                    open_error = open_event.metadata.get('errorMessage', 'Unknown error')
                    print(f"Warning: Failed to open {objectId}: {open_error}")
                    # 继续尝试放置，有些情况下即使显示关闭也可能可以放置
        
        # 执行放置
        try:
            # AI2Thor的PutObject动作使用objectId参数（不是receptacleObjectId）
            event = self.controller.step(action="PutObject", objectId=objectId)
            success = event.metadata.get('lastActionSuccess', False)
            
            if success:
                print(f"Put object into {objectId} ({target_obj.get('objectType', 'Unknown')}) succeeded")
                import time
                time.sleep(0.5)  # 模拟操作延迟
                return True, None
            else:
                error_msg = event.metadata.get('errorMessage', 'Unknown error')
                print(f"Put object into {objectId} failed: {error_msg}")
                
                # 如果是容器关闭的错误，提供更明确的反馈
                if 'closed' in error_msg.lower() or 'not open' in error_msg.lower():
                    return False, f"Receptacle {target_obj.get('objectType', 'Unknown')} is closed and cannot be opened, or it's not suitable for placing objects. Please select an open receptacle like a bowl, plate, or table."
                
                return False, error_msg
        except Exception as e:
            return False, f"Put object error: {str(e)}"
    
    def step(self, env, rgb, depth, pcd, normals, query, execute=True, 
             run_vlm=True, info=None, bboxes=None, mask_image=None, **kwargs):
        """
        执行放置技能
        
        Args:
            env: ThorGym环境（用于兼容性）
            rgb: RGB图像
            depth: 深度图
            pcd: 点云
            normals: 法向量
            query: 任务查询
            execute: 是否执行放置
            run_vlm: 是否使用VLM推理
            info: 信息字典
            bboxes: 边界框列表（可复用，但应该是容器的bbox）
            mask_image: 掩码图像（可复用）
        
        Returns:
            (success, error, capture_history, return_info)
        """
        print("ThorPutObjectSkill: Processing put object request")
        
        # 检查是否持有物体
        if not self.is_holding_object():
            return self.on_failure(
                reason_for_failure="Agent is not holding any object. Please pick up an object first.",
                reset_required=False,
                capture_history={'image': rgb, 'query': query},
                return_info={},
            )
        
        if info is None:
            info = {'save_key': 'default', 'step_idx': 0}
        
        receptacle_id = ''
        return_info = {}
        prompt_rgb = rgb.copy()
        
        # Oracle模式：手动输入容器ID
        if self.oracle_position:
            receptacle_id = input("Enter the receptacle ID (e.g., A, B, C): ")
            return_info = {
                'response': '',
                'receptacle_id': receptacle_id,
                'error_list': [],
            }
        
        # VLM推理模式
        elif run_vlm and self.use_vlm:
            # 获取容器（不是所有物体，只检测容器）
            gsam_query = ['all objects']  # 简化：检测所有物体，然后过滤容器
            
            if (bboxes is None) or (mask_image is None):
                try:
                    bboxes, mask_image = self.get_object_bboxes(rgb, query=gsam_query)
                except ImportError as e:
                    # GSAM不可用，使用AI2Thor原生API
                    print(f"GSAM not available: {e}")
                    print("Falling back to AI2Thor GetVisibleObjects API")
                    
                    # 获取所有可见物体（VLM可能看到所有物体，不仅仅是容器）
                    all_objects = self.get_visible_objects()
                    
                    # 同时获取容器列表（用于过滤，但映射应该包含所有物体）
                    receptacles = self.get_receptacles()
                    
                    if len(all_objects) == 0:
                        error = "No objects found in the scene."
                        return self.on_failure(
                            reason_for_failure=error,
                            reset_required=False,
                            capture_history={'image': rgb, 'query': query},
                            return_info={},
                        )
                    
                    # 使用所有可见物体生成bboxes（VLM可能在所有物体中选择）
                    # 建立字符ID到objectId的映射
                    bboxes = []
                    mask_image = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.int32)
                    self._char_id_to_object_id = {}  # 存储映射关系
                    
                    # 限制物体数量，避免超出26个字母
                    max_objects = min(len(all_objects), 26)
                    
                    for idx in range(max_objects):
                        obj = all_objects[idx]
                        obj_id = chr(ord('A') + idx)
                        # 创建简化的bbox（实际应从物体位置计算）
                        img_h, img_w = rgb.shape[:2]
                        bbox_width = img_w // 4
                        bbox_height = img_h // 4
                        x1 = (idx % 4) * bbox_width + 50
                        y1 = (idx // 4) * bbox_height + 50
                        x2 = x1 + bbox_width - 100
                        y2 = y1 + bbox_height - 100
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(img_w-1, x2), min(img_h-1, y2)
                        
                        bbox = [obj_id, x1, y1, x2, y2]
                        bboxes.append(bbox)
                        # 建立映射：字符ID -> AI2Thor objectId
                        self._char_id_to_object_id[obj_id] = obj.get('objectId', '')
                    
                    print(f"Created mapping for {len(self._char_id_to_object_id)} objects (receptacles: {len(receptacles)})")
            
            # 过滤bboxes，只保留容器的（简化：假设所有bbox都是容器）
            if len(bboxes) == 0:
                error = "No receptacles found in the scene."
                return self.on_failure(
                    reason_for_failure=error,
                    reset_required=False,
                    capture_history={'image': rgb, 'query': query},
                    return_info={},
                )
            
            # 保存overlay图像（用于调试）
            try:
                overlay_image = U.overlay_xmem_mask_on_image(
                    rgb.copy(),
                    np.array(mask_image),
                    use_white_bg=False,
                    rgb_alpha=0.3
                )
                U.save_image(overlay_image, os.path.join(self.vis_dir, f'overlay_image_{info["save_key"]}.png'))
            except Exception:
                pass
            
            img_size = min(mask_image.shape) if mask_image is not None else min(rgb.shape[:2])
            self.prompt_args['radius'] = int(img_size * self.prompt_args['radius_per_pixel'])
            self.prompt_args['fontsize'] = int(img_size * 30 * self.prompt_args['radius_per_pixel'])
            
            # 计算距离（如果pcd可用）
            bbox_id2dist = {}
            for bbox in bboxes:
                if pcd is not None and len(pcd.shape) == 3:
                    center = (bbox[1] + bbox[3]) // 2, (bbox[2] + bbox[4]) // 2
                    if (center[1] < pcd.shape[0] and center[0] < pcd.shape[1] and 
                        center[1] >= 0 and center[0] >= 0):
                        pos_wrt_base = pcd[center[1], center[0]]
                        if not np.any(np.isnan(pos_wrt_base)):
                            dist = np.linalg.norm(pos_wrt_base[:2])
                            bbox_id2dist[bbox[0]] = dist
                        else:
                            bbox_id2dist[bbox[0]] = 0.0
                    else:
                        bbox_id2dist[bbox[0]] = 0.0
                else:
                    bbox_id2dist[bbox[0]] = 0.0
            
            info.update({
                'bbox_ignore_ids': [0],
                'bbox_id2dist': bbox_id2dist,
            })
            
            # 生成标注图像（标注容器）
            prompt_rgb, obj_bbox_list = bbox_prompt_img(
                im=rgb.copy(),
                info=info,
                bboxes=bboxes,
                prompt_args=self.prompt_args,
            )
            
            if self.method == "ours_no_markers":
                prompt_rgb = rgb.copy()
            
            U.save_image(prompt_rgb, os.path.join(self.vis_dir, f'prompt_img_{info["save_key"]}.png'))
            
            # 调用VLM
            encoded_image = U.encode_image(prompt_rgb)
            response = self.vlm_runner(
                encoded_image=encoded_image,
                history_msgs=None,
                make_prompt_func=make_prompt,
                make_prompt_func_kwargs={
                    'query': query,
                    'info': info,
                    'method': self.method,
                },
            )
            
            if depth is not None:
                try:
                    U.save_image(depth.astype(np.uint8), os.path.join(self.vis_dir, f'depth_{info["save_key"]}.png'))
                except Exception:
                    pass
            
            receptacle_id, return_info = self.get_param_from_response(
                response, 
                obj_bbox_list=obj_bbox_list,
                execute=execute
            )
        else:
            # 不使用VLM
            prompt_rgb = rgb.copy()
            response = ''
            receptacle_id = ''
            return_info = {
                'response': response,
                'receptacle_id': receptacle_id,
                'error_list': [],
            }
        
        # 捕获历史
        capture_history = {
            'image': prompt_rgb,
            'query': query,
            'model_response': receptacle_id,
            'full_response': response if run_vlm else '',
            'receptacle_id': receptacle_id,
            'model_analysis': '',
        }
        
        self.save_model_output(
            rgb=prompt_rgb,
            response=response if run_vlm else '',
            subtitles=[f'Task Query: {query}', f'Receptacle ID: {receptacle_id}'],
            img_file=os.path.join(self.vis_dir, f'output_{info["save_key"]}.png'),
        )
        
        # 检查错误
        if len(return_info.get('error_list', [])) > 0:
            error = "Following errors have been produced: "
            for e in return_info['error_list']:
                error += f"{e}, "
            error = error[:-2]
            return self.on_failure(
                reason_for_failure=error,
                reset_required=False,
                capture_history=capture_history,
                return_info=return_info,
            )
        
        if not receptacle_id:
            return self.on_failure(
                reason_for_failure="No receptacle ID specified",
                reset_required=False,
                capture_history=capture_history,
                return_info=return_info,
            )
        
        # 执行放置
        if execute:
            # 将字符ID映射到AI2Thor的objectId
            target_objectId = None
            
            # 如果receptacle_id是字符（如'A', 'B', 'E', 'I'），从映射中获取objectId
            if hasattr(self, '_char_id_to_object_id'):
                if receptacle_id in self._char_id_to_object_id:
                    target_objectId = self._char_id_to_object_id[receptacle_id]
                    print(f"Mapping character ID '{receptacle_id}' to objectId '{target_objectId}'")
                else:
                    # 映射中没有找到，打印调试信息
                    print(f"Warning: Receptacle ID '{receptacle_id}' not found in mapping.")
                    print(f"Available IDs in mapping: {list(self._char_id_to_object_id.keys())[:10]}...")
            
            # 如果还没有找到，尝试其他方式
            if target_objectId is None or target_objectId == '':
                if isinstance(receptacle_id, str) and len(receptacle_id) > 1:
                    # 可能是直接的objectId（如'Bowl_xxx'）
                    target_objectId = receptacle_id
                    print(f"Using receptacle_id as direct objectId: {target_objectId}")
                else:
                    # 尝试从所有可见物体中按索引查找
                    all_objects = self.get_visible_objects()
                    if isinstance(receptacle_id, str) and len(receptacle_id) == 1:
                        idx = ord(receptacle_id.upper()) - ord('A')
                        if 0 <= idx < len(all_objects):
                            target_objectId = all_objects[idx].get('objectId', '')
                            obj_type = all_objects[idx].get('objectType', 'Unknown')
                            print(f"Found object at index {idx}: {target_objectId} ({obj_type})")
            
            # 检查query中是否提到特定容器类型（如bowl, plate）
            # 如果任务明确要求特定类型，优先查找该类型
            query_lower = query.lower()
            preferred_types = []
            if 'bowl' in query_lower:
                preferred_types.append('bowl')
            if 'plate' in query_lower:
                preferred_types.append('plate')
            if 'table' in query_lower:
                preferred_types.append('table')
            
            # 如果任务明确要求特定容器类型，优先在所有可见物体中查找匹配的容器
            # 这会覆盖VLM的选择，确保使用正确的容器类型
            if preferred_types:
                all_objects = self.get_visible_objects()
                # 在所有可见物体中查找匹配任务要求的容器
                for obj in all_objects:
                    obj_type_lower = obj.get('objectType', '').lower()
                    if any(pref_type in obj_type_lower for pref_type in preferred_types):
                        # 找到匹配的容器类型，优先使用（如果是开放容器）
                        if not obj.get('openable', False) or obj.get('isOpen', False):
                            target_objectId = obj.get('objectId', '')
                            print(f"✓ Task requires {preferred_types}, overriding VLM selection and using: {obj.get('objectType', 'Unknown')} ({target_objectId})")
                            break
            
            # 如果找到了对象，但可能不是最优选择，尝试智能后备
            if target_objectId and target_objectId != '':
                all_objects = self.get_visible_objects()
                target_obj_info = None
                for obj in all_objects:
                    if obj.get('objectId') == target_objectId:
                        target_obj_info = obj
                        break
                
                # 如果目标对象是关闭的容器，且任务要求bowl/plate等开放容器，尝试查找更合适的
                if target_obj_info:
                    obj_type = target_obj_info.get('objectType', '').lower()
                    is_closed_openable = target_obj_info.get('openable', False) and not target_obj_info.get('isOpen', False)
                    
                    # 如果当前选择不合适，尝试找更合适的容器
                    if is_closed_openable and preferred_types:
                        print(f"Current selection is a closed container ({target_obj_info.get('objectType', 'Unknown')}), but task prefers: {preferred_types}")
                        
                        # 打印所有可见物体的类型，用于调试
                        print("Visible objects in scene:")
                        for i, obj in enumerate(all_objects[:15]):  # 只打印前15个
                            obj_type = obj.get('objectType', 'Unknown')
                            is_open = obj.get('isOpen', False) if obj.get('openable', False) else 'N/A'
                            print(f"  [{i}] {obj_type} (ID: {obj.get('objectId', '')[:30]}..., openable: {obj.get('openable', False)}, isOpen: {is_open})")
                        
                        # 在所有可见物体中查找匹配的容器
                        found_better = False
                        for obj in all_objects:
                            obj_type_lower = obj.get('objectType', '').lower()
                            if any(pref_type in obj_type_lower for pref_type in preferred_types):
                                # 找到匹配的容器类型
                                # 优先选择不需要打开的容器（如bowl, plate）或已经打开的容器
                                if not obj.get('openable', False) or obj.get('isOpen', False):
                                    target_objectId = obj.get('objectId', '')
                                    print(f"✓ Found better receptacle: {obj.get('objectType', 'Unknown')} ({target_objectId})")
                                    found_better = True
                                    break
                        
                        if not found_better:
                            # 如果没找到匹配的开放容器，但任务明确要求特定类型，尝试放宽条件
                            print(f"Warning: No suitable open receptacle found for {preferred_types}, but continuing with current selection")
                            # 可以选择不继续，或者尝试打开当前容器
                    
                    # 即使不是关闭的容器，如果任务明确要求特定类型，也应该检查是否匹配
                    elif preferred_types:
                        obj_type_lower = target_obj_info.get('objectType', '').lower()
                        if not any(pref_type in obj_type_lower for pref_type in preferred_types):
                            # 当前选择不匹配任务要求的类型，尝试查找匹配的
                            print(f"Current selection ({obj_type_lower}) doesn't match task requirement: {preferred_types}")
                            for obj in all_objects:
                                obj_type_lower_obj = obj.get('objectType', '').lower()
                                if any(pref_type in obj_type_lower_obj for pref_type in preferred_types):
                                    # 找到匹配的容器
                                    if not obj.get('openable', False) or obj.get('isOpen', False):
                                        target_objectId = obj.get('objectId', '')
                                        print(f"✓ Found matching receptacle: {obj.get('objectType', 'Unknown')} ({target_objectId})")
                                        break
            
            if target_objectId is None or target_objectId == '':
                return self.on_failure(
                    reason_for_failure=f"Cannot map receptacle_id '{receptacle_id}' to objectId. Receptacle may not be visible or mapping not established.",
                    reset_required=False,
                    capture_history=capture_history,
                    return_info=return_info,
                )
            
            # 使用objectId执行放置
            success, error = self.execute_put(target_objectId)
            
            if not success:
                return self.on_failure(
                    reason_for_failure=error or "Put object action failed",
                    reset_required=False,
                    capture_history=capture_history,
                    return_info=return_info,
                )
        
        return self.on_success(
            capture_history=capture_history,
            return_info=return_info,
        )

