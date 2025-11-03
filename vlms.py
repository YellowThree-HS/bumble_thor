"""VLM Helper Functions for my_demo - 独立实现避免代理问题."""
import base64
import numpy as np
from openai import OpenAI
from termcolor import colored
import sys
import os

# 添加 bumble 路径以使用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import bumble.utils.utils as U


class GPT4V:
    """GPT4V VLM - 修复代理兼容性问题."""

    def __init__(self, openai_api_key, model_name='gpt-4o-2024-05-13', base_url=None):
        self.model_name = model_name
        
        # 解决代理问题的关键：
        # 1. 清除所有代理环境变量（避免 httpx 尝试使用 SOCKS 代理）
        # 2. 使用 monkey patch 移除 OpenAI SDK 的 proxies 参数
        
        # 临时清除所有代理环境变量
        old_env = {}
        proxy_vars = ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 
                     'ALL_PROXY', 'all_proxy', 'SOCKS_PROXY', 'socks_proxy',
                     'NO_PROXY', 'no_proxy']
        for var in proxy_vars:
            if var in os.environ:
                old_env[var] = os.environ.pop(var)
        
        # 使用 monkey patch 绕过 OpenAI SDK 的代理处理
        import openai._base_client
        
        # 保存原始的 SyncHttpxClientWrapper.__init__ 方法
        original_init = openai._base_client.SyncHttpxClientWrapper.__init__
        
        # 创建一个补丁版本的 __init__，移除 proxies 参数
        def patched_init(self_wrapper, *args, **kwargs):
            # 移除 proxies 参数如果存在
            kwargs.pop('proxies', None)
            return original_init(self_wrapper, *args, **kwargs)
        
        # 应用补丁
        openai._base_client.SyncHttpxClientWrapper.__init__ = patched_init
        
        try:
            # 在清除代理环境和补丁生效的情况下初始化 OpenAI 客户端
            if base_url:
                self.client = OpenAI(api_key=openai_api_key, base_url=base_url)
            else:
                self.client = OpenAI(api_key=openai_api_key)
        finally:
            # 恢复环境变量
            os.environ.update(old_env)

    def create_msg_history(self, history_instruction, history_desc, history_model_analysis, history_imgs):
        messages = []
        messages.append({'role': 'user', 'content': [{'type': 'text', 'text': history_instruction}]})

        # Add history of descriptions, imgs, and model analysis. Model analysis is from the assistant.
        assert len(history_desc) == len(history_imgs) == len(history_model_analysis)

        for desc, img, model_analysis in zip(history_desc, history_imgs, history_model_analysis):
            user_content = []
            user_content.append({'type': 'text', 'text': desc})
            if img is not None:
                base64_image_str = base64.b64encode(img).decode('utf-8')
                image_url = f'data:image/jpeg;base64,{base64_image_str}'
                user_content.append({'type': 'image_url', 'image_url': {'url': image_url}})
            messages.append({'role': 'user', 'content': user_content})

            model_content = []
            model_content.append({'type': 'text', 'text': model_analysis})
            messages.append({'role': 'assistant', 'content': model_content})

        return messages

    def query(self, instruction, prompt_seq, temperature=0, max_tokens=2048, history=None, return_full_chat=False):
        """Queries GPT-4V."""
        messages = []
        # Add instructions as user which are in plain text
        messages.append({'role': 'user', 'content': [{'type': 'text', 'text': instruction}]})

        if history:
            print("history is provided")
            messages.extend(history)

        # prompt_seq is a list of strings and np.ndarrays
        content = []
        for elem in prompt_seq:
            if isinstance(elem, str):
                content.append({'type': 'text', 'text': elem})
            elif isinstance(elem, np.ndarray):
                base64_image_str = base64.b64encode(elem).decode('utf-8')
                image_url = f'data:image/jpeg;base64,{base64_image_str}'
                content.append({'type': 'image_url', 'image_url': {'url': image_url}})
        messages.append({'role': 'user', 'content': content})

        error = False
        retry = True
        response = None
        while retry:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                retry = False
                error = False
            except Exception as e:
                print(f"WARNING!!! OPENAI CHAT FAILED: {str(e)}")
                error = True
                pass

            if error:
                retry = U.confirm_user(True, 'Press y to retry and n to skip')
            else:
                retry = False

        if error:
            print(colored('Error in querying OpenAI.', 'red'))
            return ""

        if return_full_chat:
            messages.append({'role': 'assistant', 'content': response.choices[0].message.content})
            return response.choices[0].message.content, messages

        return response.choices[0].message.content
    
    def get_response(self, messages, temperature=0, max_tokens=2048):
        """
        直接接受 OpenAI 格式的消息列表并返回响应
        
        Args:
            messages: OpenAI 格式的消息列表，例如:
                [
                    {"role": "user", "content": [...]},
                    {"role": "assistant", "content": "..."},
                    ...
                ]
            temperature: 温度参数
            max_tokens: 最大token数
        
        Returns:
            response: 模型响应文本
        """
        error = False
        retry = True
        response = None
        while retry:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                retry = False
                error = False
            except Exception as e:
                print(f"WARNING!!! OPENAI CHAT FAILED: {str(e)}")
                error = True
                pass

            if error:
                retry = U.confirm_user(True, 'Press y to retry and n to skip')
            else:
                retry = False

        if error:
            print(colored('Error in querying OpenAI.', 'red'))
            return ""

        return response.choices[0].message.content

