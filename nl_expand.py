"""
自然语言提示词扩写。
不依赖额外的OpenRouter等外部LLM API,直接用AstrBot本身已经配置好的模型
(默认用陆渊主对话同款模型,也可以在配置里单独指定一个provider_id用更便宜的模型)。
"""

from __future__ import annotations

from typing import Optional

from astrbot.api import logger

EXPAND_PROMPT_TEMPLATE = """你是专业的NovelAI图像生成提示词专家。请把下面用户的中文/口语化描述,转换成适合NovelAI使用的英文tag式提示词。

规则:
- 如果描述中出现可能有作品出处的角色名,尽量使用该角色在danbooru等图站常见的标准英文tag写法
- 优先使用逗号分隔的danbooru风格tag,难以用tag表达的部分用简洁英文短句补充
- 按 主体 -> 外观特征 -> 动作/姿势 -> 服装/装饰 -> 背景 -> 画风 的顺序组织
- 如果用户描述比较简单或模糊,在不偏离原意的前提下合理补充必要细节(主体特征/构图/背景),让画面更完整
- 不要添加分辨率、采样器等参数,不要添加质量词(best quality等,会由插件自动处理)
- **重要**: 如果用户的描述里已经包含 NovelAI 的权重语法(形如 `数字::内容::`,比如 `1.5::artist:xxx::`、`4::masterpiece::`),这部分原样保留、原样输出,不要翻译、不要改写、不要去掉里面的双冒号,只转换其它的自然语言部分
- 只输出最终的英文提示词本身,不要任何解释、前缀、引号或换行

用户描述: {user_input}

请直接输出转换后的英文提示词:"""


async def expand_prompt(
    context,
    user_input: str,
    provider_id: str = "",
) -> Optional[str]:
    """调用AstrBot配置好的LLM,把中文描述转换成NovelAI风格的英文提示词。
    失败时返回 None(调用方应该回退到直接使用用户原始输入)。
    """
    user_input = (user_input or "").strip()
    if not user_input:
        return None

    provider = None
    if provider_id:
        try:
            provider = context.get_provider_by_id(provider_id)
        except Exception as e:
            logger.warning(f"[NovelAI] 指定的扩写模型 {provider_id} 获取失败,回退到默认模型: {e}")

    if not provider:
        try:
            provider = context.get_using_provider()
        except Exception as e:
            logger.warning(f"[NovelAI] 获取默认模型失败: {e}")
            return None

    if not provider:
        logger.warning("[NovelAI] 没有可用的LLM provider,无法扩写提示词")
        return None

    prompt = EXPAND_PROMPT_TEMPLATE.format(user_input=user_input)
    try:
        resp = await provider.text_chat(prompt=prompt, session_id="novelai_nl_expand_internal")
        text = (resp.completion_text or "").strip()
        # 防止模型偶尔多嘴加了引号或者"提示词："之类的前缀
        text = text.strip('"').strip("'").strip()
        for prefix in ("提示词：", "提示词:", "Prompt:", "prompt:"):
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        return text or None
    except Exception as e:
        logger.warning(f"[NovelAI] 提示词扩写调用失败: {e}")
        return None
