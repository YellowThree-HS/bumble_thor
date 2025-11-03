"""
Thor PickupSkill - 完全独立于ROS的抓取技能
实现BUMBLE PickupSkill的核心功能，但使用AI2Thor API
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
    The below instructions are used to prompt the model for skill parameter prediction and not skill selection.
    query: str is the main (sub)task description
    info: dictionary of information required to prompt the model
    '''
    if method == "ours":
        visual_instructions = [
            "the image of the scene marked with object id",
            "image",
            "The object_id is the character marked in circle next to the object. ",
            "describe all the objects in the scene. Then, ",
            " id"
        ]
    elif method == "llm_baseline":
        visual_instructions = [
            "a description of the scene, a description of the objects by their id",
            "object descriptions",
            "",
            "",
            " id",
        ]
    elif method == "ours_no_markers":
        visual_instructions = [
            "the image of the scene",
            "image",
            "",
            "describe all the objects in the scene. Then, ",
            "",
        ]
    else:
        raise NotImplementedError
    instructions = f"""
INSTRUCTIONS:
You are tasked to predict the object{visual_instructions[4]} that the robot must pick up to complete the task. You are provided with {visual_instructions[0]}, and the task of the robot. You can ONLY select the object{visual_instructions[4]} present in the {visual_instructions[1]}. The object{visual_instructions[4]}s are NOT serially ordered.

You are a five-time world champion in this game. Output only one object{visual_instructions[4]}, do NOT leave it empty. {visual_instructions[2]}First, {visual_instructions[3]}give a short analysis of how you would chose the object. Then, select object that must be picked up to complete the task. Finally, provide the object{visual_instructions[4]} that must be picked up in a valid JSON of this format:
{{"object_id": ""}}
"""

    if llm_baseline_info:
        instructions += f"""\n
SCENE DESCRIPTION:
{llm_baseline_info['im_scene_desc']}
OBJECT ID DESCRIPTIONS:
{llm_baseline_info['obj_descs']}"""

    task_prompt = f"""\nTASK DESCRIPTION: {query}"""
    task_prompt += f"""
ANSWER: Let's think step by step.""".strip()
    return instructions, task_prompt


class ThorPickupSkill(ThorSkillBase):
    """
    AI2Thor版本的PickupSkill
    
    完全独立于ROS，使用AI2Thor的PickupObject API
    """
    
    def __init__(self, controller=None, env=None, oracle_position=False, 
                 use_vlm=True, debug=False, run_dir=None, prompt_args=None,
                 vlm=None, method="ours", *args, **kwargs):
        """
        Args:
            controller: AI2Thor Controller实例
            env: ThorGym环境实例
            oracle_position: 是否使用手动输入物体ID（用于测试）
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
        
        self.vis_dir = os.path.join(run_dir, 'pickup') if run_dir else './output/pickup'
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
        
        self.skill_name = "pick_up_object"
        self.skill_descs = f"""
skill_name: {self.skill_name}
arguments: object_of_interest
description: pick_up_object skill moves its arms to pick up the object specified in the argument object_of_interest. The pick_up_object skill can only pick up objects within the reach of its arms and does not control the robot base. The robot cannot pick up heavy objects like chairs, tables, etc.
""".strip()
    
    def get_param_from_response(self, response, obj_bbox_list, pcd, mask_image, execute=True):
        """
        从VLM响应中提取物体ID参数
        
        Args:
            response: VLM响应文本
            obj_bbox_list: 物体边界框列表
            pcd: 点云（用于验证，在AI2Thor中可能不需要）
            mask_image: 掩码图像（用于验证）
            execute: 是否执行（如果False，只返回ID不验证位置）
        
        Returns:
            (object_id, return_info): 物体ID（字符）和返回信息
        """
        return_info = {}
        return_info['response'] = response
        return_info['error_list'] = []
        object_id = ''
        
        try:
            object_id = U.extract_json(response, 'object_id')
            print(f"Extracted object ID: {object_id}")
        except Exception as e:
            print(f"Error extracting object_id: {e}")
            error = 'Invalid response format. Please provide the object_id in a valid JSON format.'
            return_info['error_list'].append(error)
            object_id = ''
        
        return_info['object_id'] = object_id
        
        # 验证object_id是否在场景中
        bbox_selected = [bbox for bbox in obj_bbox_list if bbox.obj_id.lower() == object_id.lower()]
        if len(bbox_selected) == 0:
            error = f"Object id {object_id} not found in the scene."
            return_info['error_list'].append(error)
            return None, return_info
        
        if not execute:
            return object_id, return_info
        
        # 在AI2Thor中，我们不需要计算精确的抓取位置
        # 只需要object_id，PickupObject API会自动处理
        bbox = bbox_selected[0].bbox
        return_info['bbox'] = bbox
        coord = (int((bbox[1]+bbox[3])/2.0), int((bbox[2]+bbox[4])/2.0))
        return_info['coord'] = coord
        
        return object_id, return_info
    
    def execute_pickup(self, object_id):
        """
        使用AI2Thor执行抓取动作
        
        Args:
            object_id: 物体ID（字符，如 'A', 'B', 'C'）或AI2Thor的objectId（字符串）
        
        Returns:
            success: bool - 抓取是否成功
            error: str or None - 错误信息
        """
        if self.controller is None:
            return False, "Controller not initialized"
        
        # 如果有holding对象，先放下
        event = self.controller.last_event
        if event.metadata.get('inventoryObjects'):
            print("Agent already holding an object, dropping it first...")
            drop_event = self.controller.step(action="DropHandObject")
            if not drop_event.metadata.get('lastActionSuccess', False):
                print("Warning: Failed to drop existing object")
        
        # 将字符ID映射到AI2Thor的objectId
        objectId = None
        if hasattr(self, '_char_id_to_object_id') and object_id in self._char_id_to_object_id:
            # 字符ID映射（如'A' -> 'Apple_3fef4551'）
            objectId = self._char_id_to_object_id[object_id]
            print(f"Mapping character ID '{object_id}' to objectId '{objectId}'")
        elif isinstance(object_id, str) and len(object_id) > 1:
            # 可能是直接的objectId（如'Apple_3fef4551'）
            objectId = object_id
        else:
            # 尝试从可见物体中查找
            objects = self.get_visible_objects()
            pickable_objects = [obj for obj in objects if obj.get('pickupable', False) and obj.get('visible', False)]
            
            # 如果object_id是单个字符，尝试索引
            if isinstance(object_id, str) and len(object_id) == 1:
                idx = ord(object_id.upper()) - ord('A')
                if 0 <= idx < len(pickable_objects):
                    objectId = pickable_objects[idx].get('objectId', '')
                    print(f"Using index {idx} to find objectId '{objectId}'")
        
        if objectId is None or objectId == '':
            return False, f"Cannot map object_id '{object_id}' to AI2Thor objectId. Object may not be visible or not in the mapping."
        
        # 验证物体是否真的可见
        objects = self.get_visible_objects()
        target_obj = None
        for obj in objects:
            if obj.get('objectId') == objectId:
                target_obj = obj
                break
        
        if target_obj is None:
            return False, f"Object '{objectId}' not found in visible objects. Object may not be in the current view."
        
        if not target_obj.get('visible', False):
            return False, f"Object '{objectId}' exists but is not visible. Please move closer or adjust camera angle."
        
        # 执行抓取
        try:
            event = self.controller.step(action="PickupObject", objectId=objectId)
            success = event.metadata.get('lastActionSuccess', False)
            
            if success:
                print(f"Pickup object {objectId} ({target_obj.get('objectType', 'Unknown')}) succeeded")
                import time
                time.sleep(0.5)  # 模拟操作延迟
                return True, None
            else:
                error_msg = event.metadata.get('errorMessage', 'Unknown error')
                print(f"Pickup object {objectId} failed: {error_msg}")
                return False, error_msg
        except Exception as e:
            return False, f"Pickup error: {str(e)}"
    
    def step(self, env, rgb, depth, pcd, normals, query, execute=True, 
             run_vlm=True, info=None, bboxes=None, mask_image=None, arm='left', **kwargs):
        """
        执行抓取技能
        
        Args:
            env: ThorGym环境（用于兼容性）
            rgb: RGB图像
            depth: 深度图
            pcd: 点云
            normals: 法向量
            query: 任务查询
            execute: 是否执行抓取
            run_vlm: 是否使用VLM推理
            info: 信息字典
            bboxes: 边界框列表（可复用）
            mask_image: 掩码图像（可复用）
            arm: 手臂名称（'left'或'right'，AI2Thor中通常使用左手）
        
        Returns:
            (success, error, capture_history, return_info)
        """
        print("ThorPickupSkill: Processing pickup request")
        
        if info is None:
            info = {'save_key': 'default', 'step_idx': 0}
        
        object_id = ''
        return_info = {}
        prompt_rgb = rgb.copy()
        
        # Oracle模式：手动输入物体ID
        if self.oracle_position:
            object_id = input("Enter the object ID (e.g., A, B, C): ")
            return_info = {
                'response': '',
                'object_id': object_id,
                'error_list': [],
            }
        
        # 简单自动模式：不使用VLM，根据query自动查找匹配的物体
        elif not run_vlm or not self.use_vlm:
            print("Using simple auto-selection mode (no VLM)")
            objects = self.get_visible_objects()
            pickable_objects = [obj for obj in objects if obj.get('pickupable', False) and obj.get('visible', False)]
            
            if len(pickable_objects) == 0:
                error = "No pickupable objects found in the scene."
                return self.on_failure(
                    reason_for_failure=error,
                    reset_required=False,
                    capture_history={'image': rgb, 'query': query},
                    return_info={},
                )
            
            # 从query中提取关键词，尝试匹配物体类型
            query_lower = query.lower()
            target_object = None
            
            # 常见物体类型的匹配关键词
            object_keywords = {
                'apple': ['apple'],
                'bowl': ['bowl'],
                'plate': ['plate'],
                'cup': ['cup', 'mug'],
                'book': ['book'],
                'key': ['key'],
                'pen': ['pen', 'pencil'],
            }
            
            # 尝试根据query找到匹配的物体
            for keyword, synonyms in object_keywords.items():
                if any(syn in query_lower for syn in synonyms):
                    for obj in pickable_objects:
                        obj_type = obj.get('objectType', '').lower()
                        if keyword in obj_type:
                            target_object = obj
                            print(f"Auto-selected: {obj.get('objectType', 'Unknown')} (ID: {obj.get('objectId', '')[:50]}...)")
                            break
                    if target_object:
                        break
            
            # 如果没找到匹配的，使用第一个可见的可抓取物体
            if target_object is None:
                target_object = pickable_objects[0]
                print(f"Auto-selected first visible pickupable object: {target_object.get('objectType', 'Unknown')} (ID: {target_object.get('objectId', '')[:50]}...)")
            
            # 直接使用objectId，不需要字符ID映射
            object_id = target_object.get('objectId', '')
            return_info = {
                'response': f'Auto-selected {target_object.get("objectType", "Unknown")}',
                'object_id': object_id,
                'error_list': [],
            }
        
        # VLM推理模式
        elif run_vlm and self.use_vlm:
            gsam_query = ['all objects']
            if (bboxes is None) or (mask_image is None):
                try:
                    bboxes, mask_image = self.get_object_bboxes(rgb, query=gsam_query)
                except ImportError as e:
                    # GSAM不可用，使用AI2Thor原生API
                    print(f"GSAM not available: {e}")
                    print("Falling back to AI2Thor GetVisibleObjects API")
                    objects = self.get_visible_objects()
                    pickable_objects = [obj for obj in objects if obj.get('pickupable', False)]
                    
                    if len(pickable_objects) == 0:
                        error = "No pickupable objects found in the scene."
                        return self.on_failure(
                            reason_for_failure=error,
                            reset_required=False,
                            capture_history={'image': rgb, 'query': query},
                            return_info={},
                        )
                    
                    # 使用AI2Thor物体生成简化的bboxes
                    # 创建简化的bbox列表用于VLM提示
                    # 这里我们标记物体为A, B, C...
                    # 同时建立字符ID到objectId的映射
                    bboxes = []
                    mask_image = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.int32)
                    
                    # 存储字符ID到objectId的映射（用于execute_pickup）
                    self._char_id_to_object_id = {}
                    
                    # 为了简化，我们创建一个基本的bbox列表
                    # 实际使用时，可以从AI2Thor的物体位置计算bbox
                    # 只处理可见且可抓取的物体
                    visible_pickable = [obj for obj in pickable_objects if obj.get('visible', False)]
                    
                    for idx, obj in enumerate(visible_pickable):
                        # 简化：假设物体在图像中央附近（实际应该从物体3D位置投影）
                        obj_id = chr(ord('A') + idx)
                        # 创建简化的bbox（实际应从物体位置计算）
                        bbox = [obj_id, 100, 100, 300, 300]  # 占位符bbox
                        bboxes.append(bbox)
                        # 建立映射：字符ID -> AI2Thor objectId
                        self._char_id_to_object_id[obj_id] = obj.get('objectId', '')
            
            if len(bboxes) == 0:
                error = "No objects found in the scene."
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
                # overlay功能可能不可用，跳过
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
            
            # 生成标注图像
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
            
            object_id, return_info = self.get_param_from_response(
                response, 
                obj_bbox_list=obj_bbox_list, 
                pcd=pcd, 
                mask_image=np.asarray(mask_image) if mask_image is not None else None,
                execute=execute
            )
        else:
            # 不使用VLM
            prompt_rgb = rgb.copy()
            response = ''
            object_id = ''
            return_info = {
                'response': response,
                'object_id': object_id,
                'error_list': [],
            }
        
        # 捕获历史
        capture_history = {
            'image': prompt_rgb,
            'query': query,
            'model_response': object_id,
            'full_response': response if run_vlm else '',
            'object_id': object_id,
            'model_analysis': '',
        }
        
        self.save_model_output(
            rgb=prompt_rgb,
            response=response if run_vlm else '',
            subtitles=[f'Task Query: {query}', f'Object ID: {object_id}'],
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
        
        if not object_id:
            # 如果VLM没有返回object_id，尝试fallback到简单自动模式
            print("Warning: VLM did not return object_id, falling back to auto-selection")
            objects = self.get_visible_objects()
            pickable_objects = [obj for obj in objects if obj.get('pickupable', False) and obj.get('visible', False)]
            
            if len(pickable_objects) == 0:
                return self.on_failure(
                    reason_for_failure="No object ID specified and no pickupable objects found",
                    reset_required=False,
                    capture_history=capture_history,
                    return_info=return_info,
                )
            
            # 从query中提取关键词匹配
            query_lower = query.lower()
            target_object = None
            
            object_keywords = {
                'apple': ['apple'],
                'bowl': ['bowl'],
                'plate': ['plate'],
            }
            
            for keyword, synonyms in object_keywords.items():
                if any(syn in query_lower for syn in synonyms):
                    for obj in pickable_objects:
                        obj_type = obj.get('objectType', '').lower()
                        if keyword in obj_type:
                            target_object = obj
                            break
                    if target_object:
                        break
            
            if target_object is None:
                target_object = pickable_objects[0]
            
            object_id = target_object.get('objectId', '')
            print(f"Auto-selected (fallback): {target_object.get('objectType', 'Unknown')} (ID: {object_id[:50]}...)")
        
        # 执行抓取
        if execute:
            # 使用object_id执行抓取
            if object_id:
                # execute_pickup会自动处理：
                # - 如果是字符ID（如'M'），会通过映射找到objectId
                # - 如果已经是objectId（如'Apple_xxx'），直接使用
                success, error = self.execute_pickup(object_id)
                
                # 如果映射失败，尝试fallback到自动选择模式
                if not success and error and "Cannot map" in error:
                    print(f"VLM mapping failed ({error}), falling back to auto-selection")
                    objects = self.get_visible_objects()
                    pickable_objects = [obj for obj in objects if obj.get('pickupable', False) and obj.get('visible', False)]
                    
                    if len(pickable_objects) > 0:
                        # 从query中提取关键词匹配
                        query_lower = query.lower()
                        target_object = None
                        
                        object_keywords = {
                            'apple': ['apple'],
                            'bowl': ['bowl'],
                            'plate': ['plate'],
                            'cup': ['cup', 'mug'],
                            'book': ['book'],
                        }
                        
                        for keyword, synonyms in object_keywords.items():
                            if any(syn in query_lower for syn in synonyms):
                                for obj in pickable_objects:
                                    obj_type = obj.get('objectType', '').lower()
                                    if keyword in obj_type:
                                        target_object = obj
                                        break
                                if target_object:
                                    break
                        
                        if target_object is None:
                            target_object = pickable_objects[0]
                        
                        # 使用找到的objectId重新尝试
                        new_objectId = target_object.get('objectId', '')
                        print(f"Auto-selected (fallback): {target_object.get('objectType', 'Unknown')} (ID: {new_objectId[:50]}...)")
                        success, error = self.execute_pickup(new_objectId)
            else:
                return self.on_failure(
                    reason_for_failure="No object ID specified",
                    reset_required=False,
                    capture_history=capture_history,
                    return_info=return_info,
                )
            
            if not success:
                return self.on_failure(
                    reason_for_failure=error or "Pickup action failed",
                    reset_required=False,
                    capture_history=capture_history,
                    return_info=return_info,
                )
        
        return self.on_success(
            capture_history=capture_history,
            return_info=return_info,
        )

