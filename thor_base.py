"""
Thor Skill基类 - 完全独立于ROS的Skill基类
只包含BUMBLE的核心功能（VLM、GSAM、历史管理等），不依赖ROS
"""
import os
import sys
import copy
import numpy as np

# 添加bumble路径以便导入非ROS模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# 只导入非ROS依赖的模块
import bumble.utils.utils as U
import bumble.tiago.prompters.vlms as vlms  # GPT4V
from termcolor import colored

# GSAM延迟导入（可选依赖）
GroundedSamWrapper = None
try:
    from bumble.tiago.prompters.wrappers import GroundedSamWrapper
except ImportError:
    # GSAM未安装，将在使用时提示
    pass


class ThorSkillBase:
    """
    AI2Thor版本的Skill基类 - 完全独立于ROS
    
    包含BUMBLE的核心功能：
    - VLM管理
    - GSAM物体检测
    - 历史消息管理
    - 成功/失败处理
    """
    
    def __init__(
        self,
        vlm=None,
        controller=None,
        env=None,
        method="ours",
    ):
        """
        Args:
            vlm: VLM实例（可选，默认使用GPT4V）
            controller: AI2Thor Controller实例
            env: ThorGym环境实例（可选）
            method: 方法类型 ("ours", "llm_baseline", "ours_no_markers")
        """
        # AI2Thor相关
        self.controller = controller
        self.env = env
        if controller is None and env is not None:
            self.controller = env.controller
        
        # VLM初始化
        if vlm is None:
            # 尝试从环境变量获取，如果失败则提示需要配置
            api_key = os.environ.get('OPENAI_API_KEY')
            if not api_key:
                raise ValueError(
                    "VLM not provided and OPENAI_API_KEY not set. "
                    "Please either: (1) pass vlm parameter, "
                    "(2) set OPENAI_API_KEY environment variable, "
                    "or (3) configure VLM_CONFIG in thor_eval.py"
                )
            print("Initializing GPT4V model")
            self.vlm = vlms.GPT4V(openai_api_key=api_key)
            print("GPT4V model initialized")
        else:
            self.vlm = vlm
        
        # GSAM（延迟初始化）
        self._gsam = None
        
        # 方法设置
        assert method in ["ours", "llm_baseline", "ours_no_markers"]
        self.method = method
        
        # 工具向量
        self._gripper_correction_vec = np.array([0.19, -0.03, 0.0])
    
    @property
    def gripper_correction_vec(self):
        """抓手校正向量"""
        return self._gripper_correction_vec
    
    def set_gsam(self, gsam):
        """设置GSAM实例"""
        if GroundedSamWrapper is None and gsam is not None:
            raise ImportError("GroundedSamWrapper not available. GSAM is not installed.")
        self._gsam = gsam
    
    def get_group_name(self, name):
        """获取手臂组名称（兼容性方法）"""
        if name == 'left':
            return "arm_left"
        elif name == 'right':
            return "arm_right"
        else:
            raise ValueError(f'Invalid arm name: {name}')
    
    def extract_pcd_from_env_id(self, pcd, mask_image, env_id, filter_nan=True):
        """
        从点云中提取指定环境ID的点
        
        Args:
            pcd: 点云 (H, W, 3)
            mask_image: 掩码图像 (H, W)
            env_id: 环境ID
            filter_nan: 是否过滤NaN值
        
        Returns:
            pcd_masked: 过滤后的点云
        """
        mask = mask_image == env_id
        pcd_masked = pcd[mask]
        if filter_nan:
            mask = np.all(np.isnan(pcd_masked), axis=1)
            pcd_masked = pcd_masked[~mask]
        return pcd_masked
    
    def get_object_bboxes(self, rgb, query, gsam=None):
        """
        使用GSAM检测物体并返回边界框
        
        Args:
            rgb: RGB图像
            query: 物体名称列表（如 ['all objects']）
            gsam: GSAM实例（可选，默认使用self._gsam）
        
        Returns:
            bboxes: 边界框列表 [[env_id, xmin, ymin, xmax, ymax], ...]
            final_mask_image: 掩码图像
        """
        # 检查GSAM是否可用
        if GroundedSamWrapper is None:
            raise ImportError(
                "GroundedSamWrapper not available. "
                "GSAM/GroundingDINO is not installed. "
                "For AI2Thor, you can use GetVisibleObjects API instead, "
                "or install GSAM from source."
            )
        
        # 初始化GSAM（如果需要）
        if (self._gsam is None) and (gsam is None):
            if 'SAM_CKPT_PATH' not in os.environ:
                raise ValueError("SAM_CKPT_PATH environment variable not set for GSAM")
            self._gsam = GroundedSamWrapper(sam_ckpt_path=os.environ['SAM_CKPT_PATH'])
        
        if gsam is None:
            gsam = self._gsam
        
        # 执行分割
        bboxes = []
        final_mask_image = gsam.segment(rgb, query)
        final_mask_image = np.array(final_mask_image)
        unique_labels = np.unique(final_mask_image)
        
        # 提取边界框
        for label in unique_labels:
            mask = final_mask_image == label
            nonzero = np.nonzero(mask)
            if len(nonzero[0]) > 0:
                xmin, ymin, xmax, ymax = (
                    np.min(nonzero[1]), 
                    np.min(nonzero[0]), 
                    np.max(nonzero[1]), 
                    np.max(nonzero[0])
                )
                bboxes.append([label, xmin, ymin, xmax, ymax])
        
        # 按x坐标排序
        bboxes = sorted(bboxes, key=lambda x: (x[1], x[2]))
        return bboxes, final_mask_image
    
    def vlm_runner(self, encoded_image, history_msgs=None, make_prompt_func=None, 
                    make_prompt_func_kwargs=None):
        """
        统一的VLM调用接口
        
        Args:
            encoded_image: base64编码的图像
            history_msgs: 历史消息列表
            make_prompt_func: 提示词生成函数
            make_prompt_func_kwargs: 提示词函数参数
        
        Returns:
            response: VLM响应文本
        """
        # 构建消息
        messages = []
        
        if history_msgs is not None:
            messages.extend(history_msgs)
        
        # 添加当前提示
        if make_prompt_func is not None:
            if make_prompt_func_kwargs is None:
                make_prompt_func_kwargs = {}
            instructions, task_prompt = make_prompt_func(**make_prompt_func_kwargs)
            
            # encoded_image 是 numpy buffer，需要转换为 base64 字符串
            import base64
            if isinstance(encoded_image, np.ndarray):
                # 如果是 numpy 数组（buffer），转换为 base64
                base64_image_str = base64.b64encode(encoded_image.tobytes()).decode('utf-8')
            else:
                # 如果已经是字符串，直接使用
                base64_image_str = encoded_image
            
            user_msg = {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": instructions
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image_str}"
                        }
                    },
                    {
                        "type": "text",
                        "text": task_prompt
                    }
                ]
            }
            messages.append(user_msg)
        
        # 调用VLM
        response = self.vlm.get_response(messages)
        return response
    
    def create_history_msgs(self, history, func, func_kwargs=None):
        """
        构建历史消息用于VLM
        
        Args:
            history: 历史记录列表
            func: 历史提示词生成函数
            func_kwargs: 函数参数
        
        Returns:
            messages: 消息列表
        """
        if func_kwargs is None:
            func_kwargs = {}
        
        instructions, history_desc, history_model_analysis = func(history, **func_kwargs)
        
        messages = []
        for ind, (desc, analysis) in enumerate(zip(history_desc, history_model_analysis)):
            msg = {
                "role": "user",
                "content": f"{instructions}\n{desc}\nModel Analysis: {analysis}"
            }
            messages.append(msg)
        
        return messages
    
    def on_success(self, capture_history=None, return_info=None):
        """
        成功处理
        
        Args:
            capture_history: 捕获的历史信息
            return_info: 返回信息
        
        Returns:
            (success, reason, history, return_info)
        """
        if return_info is None:
            return_info = {}
        
        if capture_history is None:
            capture_history = {}
        
        print(colored("Skill execution succeeded", "green"))
        return True, None, capture_history, return_info
    
    def on_failure(self, reason_for_failure=None, reset_required=False,
                   capture_history=None, return_info=None):
        """
        失败处理
        
        Args:
            reason_for_failure: 失败原因
            reset_required: 是否需要重置
            capture_history: 捕获的历史信息
            return_info: 返回信息
        
        Returns:
            (success, reason, history, return_info)
        """
        if return_info is None:
            return_info = {}
        
        if capture_history is None:
            capture_history = {}
        
        error_msg = reason_for_failure or "Unknown error"
        print(colored(f"Skill execution failed: {error_msg}", "red"))
        
        return False, error_msg, capture_history, return_info
    
    def save_model_output(self, rgb, response, subtitles=None, img_file=None):
        """
        保存模型输出（用于调试）
        
        Args:
            rgb: RGB图像
            response: VLM响应
            subtitles: 字幕列表
            img_file: 保存路径
        """
        if img_file is None:
            return
        
        os.makedirs(os.path.dirname(img_file), exist_ok=True)
        
        # 如果有字幕，可以叠加到图像上（简化实现）
        # 这里只保存图像和响应到文件
        U.save_image(rgb, img_file)
        
        # 保存响应文本
        txt_file = img_file.replace('.png', '.txt')
        with open(txt_file, 'w') as f:
            if subtitles:
                for subtitle in subtitles:
                    f.write(subtitle + '\n')
            f.write('\nResponse:\n' + response)
    
    # AI2Thor特定方法
    def get_agent_position(self):
        """获取agent当前位置"""
        if self.controller is None:
            return None
        event = self.controller.last_event
        agent = event.metadata.get('agent', {})
        return agent.get('position', None)
    
    def get_agent_rotation(self):
        """获取agent当前旋转"""
        if self.controller is None:
            return None
        event = self.controller.last_event
        agent = event.metadata.get('agent', {})
        return agent.get('rotation', None)
    
    def get_visible_objects(self):
        """获取可见物体列表"""
        if self.controller is None:
            return []
        event = self.controller.last_event
        all_objects = event.metadata.get('objects', [])
        # 过滤出真正可见的物体（AI2Thor的GetVisibleObjects返回所有物体，不只是可见的）
        visible_objects = [obj for obj in all_objects if obj.get('visible', False)]
        return visible_objects
