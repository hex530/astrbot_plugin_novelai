"""NovelAI API 调用逻辑。"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import aiohttp

from .constants import (
    get_negative_preset,
    get_quality_tags,
    get_skip_cfg_above_sigma,
    get_uc_preset_value,
    position_to_float,
)
from .image_utils import extract_zip_image
from .nai_models import (
    build_image2image,
    build_inpaint,
    build_nai3_text2image,
    build_nai45c_text2image,
    build_nai45f_text2image,
    build_nai4cp_text2image,
    build_nai4f_text2image,
    build_naif3_text2image,
)
from .parser import CharacterPrompt, ParsedParams


# ============================================================
# 与 astrbot_plugin_ladder (梯子插件) 的联动
# 没有显式配置 proxy 时,实时回退读取梯子插件共享的代理状态。
# ============================================================
_LADDER_STATE_PATH = Path("data/ladder_proxy/state.json")
_ladder_cache: Dict[str, Any] = {"mtime": None, "data": None}


def _get_ladder_proxy_url() -> Optional[str]:
    try:
        mtime = _LADDER_STATE_PATH.stat().st_mtime
    except OSError:
        return None
    try:
        if _ladder_cache["mtime"] != mtime:
            with open(_LADDER_STATE_PATH, "r", encoding="utf-8") as f:
                _ladder_cache["data"] = json.load(f)
            _ladder_cache["mtime"] = mtime
        data = _ladder_cache["data"] or {}
        if data.get("enabled"):
            return data.get("proxy_url") or None
    except Exception:
        return None
    return None


class NovelAIAPIError(Exception):
    """NovelAI接口调用失败。"""


_MODEL_BUILDERS = {
    "nai-diffusion-4-5-full": build_nai45f_text2image,
    "nai-diffusion-4-5-curated": build_nai45c_text2image,
    "nai-diffusion-4-full": build_nai4f_text2image,
    "nai-diffusion-4-curated-preview": build_nai4cp_text2image,
    "nai-diffusion-3": build_nai3_text2image,
    "nai-diffusion-furry-3": build_naif3_text2image,
}


class NovelAIAPI:
    API_URL = "https://image.novelai.net/ai/generate-image"

    def __init__(
        self,
        token: str,
        proxy: Optional[str] = None,
        *,
        quality_words: str = "",
        preset_uc: str = "",
    ) -> None:
        if not token:
            raise NovelAIAPIError("未配置NovelAI Token")
        self.token = token
        self._explicit_proxy = proxy
        self._session: Optional[aiohttp.ClientSession] = None
        self.quality_words = quality_words
        self.preset_uc = preset_uc

    @property
    def proxy(self) -> Optional[str]:
        if self._explicit_proxy:
            return self._explicit_proxy
        return _get_ladder_proxy_url()

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=180)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    def build_payload(
        self,
        parsed: ParsedParams,
        *,
        model: str,
        base_image: Optional[str] = None,
        mask_image: Optional[str] = None,
        character_reference: Optional[str] = None,
    ) -> Tuple[dict, int]:
        builder = _MODEL_BUILDERS.get(model)
        if not builder:
            raise NovelAIAPIError(f"不支持的模型: {model}")

        seed = parsed.seed if parsed.seed is not None else random.randint(1_000_000_000, 9_999_999_999)

        prompt = parsed.positive_prompt.strip()
        prompt_lower = prompt.lower()

        if parsed.furry_mode:
            prompt = f"fur dataset, {prompt}"

        quality_tags = get_quality_tags(model)
        if parsed.add_quality_tags and quality_tags:
            prompt = f"{prompt}{quality_tags}"
            prompt_lower = prompt.lower()

        if not yn_in_prompt(prompt_lower, "best quality") or not yn_in_prompt(prompt_lower, "masterpiece"):
            custom_quality = self.quality_words.strip()
            if custom_quality:
                prompt = f"{prompt}, {custom_quality}" if prompt else custom_quality

        parsed_negative = (parsed.negative_prompt or "").strip()
        if parsed_negative:
            negative_prompt = parsed_negative
        elif self.preset_uc.strip():
            negative_prompt = self.preset_uc.strip()
        else:
            negative_prompt = get_negative_preset(model, parsed.negative_preset)
        uc_preset_value = get_uc_preset_value(model, parsed.negative_preset)
        skip_sigma = get_skip_cfg_above_sigma(model)

        characters_exist = bool(parsed.characters)
        use_zones = parsed.use_character_zones and characters_exist
        v4_positive = []
        v4_negative = []
        character_prompts = []
        if characters_exist:
            for char in parsed.characters:
                center = _character_center(char)
                v4_positive.append({"char_caption": char.positive, "centers": [center]})
                v4_negative.append({"char_caption": char.negative or "", "centers": [center]})
                character_prompts.append(
                    {
                        "prompt": char.positive,
                        "uc": char.negative or "",
                        "center": center,
                        "enabled": True,
                    },
                )

        payload = builder(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=parsed.width,
            height=parsed.height,
            scale=parsed.guidance,
            sampler=parsed.sampler,
            steps=parsed.steps,
            uc_preset=uc_preset_value,
            quality_toggle=parsed.add_quality_tags,
            auto_smea=False,
            dynamic_thresholding=False,
            controlnet_strength=1,
            legacy=False,
            add_original_image=True,
            cfg_rescale=parsed.cfg_rescale,
            noise_schedule="native",
            legacy_v3_extend=False,
            skip_cfg_above_sigma=skip_sigma,
            use_coords=use_zones,
            normalize_reference_strength_multiple=False,
            use_order=True,
            legacy_uc=False,
            seed=seed,
            character_prompts=character_prompts,
            v4_prompt_positive=v4_positive,
            v4_prompt_negative=v4_negative,
            sm=False,
            sm_dyn=False,
            use_new_shared_trial=True,
        )

        params = payload["parameters"]
        params["cfg_rescale"] = parsed.cfg_rescale
        params["seed"] = seed

        if character_reference:
            params["director_reference_images"] = [character_reference]
            params["director_reference_descriptions"] = [
                {
                    "caption": {
                        "base_caption": "character&style" if parsed.style_aware else "character",
                        "char_captions": [],
                    },
                    "legacy_uc": False,
                }
            ]
            params["director_reference_information_extracted"] = [1]
            params["director_reference_strength_values"] = [parsed.character_reference_strength]
            params["director_reference_secondary_strength_values"] = [
                max(0.0, 1.0 - parsed.character_reference_strength)
            ]

        if base_image:
            payload = build_image2image(
                payload,
                image=base_image,
                strength=parsed.base_strength,
                noise=parsed.base_noise,
                extra_noise_seed=seed,
                color_correct=False,
            )

        if mask_image:
            payload = build_inpaint(
                payload,
                mask=mask_image,
                strength=parsed.base_strength,
                noise=parsed.base_noise,
                extra_noise_seed=seed,
                color_correct=False,
            )

        return payload, seed

    async def check_token(self, proxy_override: Optional[str] = None) -> Tuple[bool, str]:
        """真正问一次NovelAI官方"这个token有效吗",查的是账号订阅信息接口,
        不会消耗生成次数/Anlas,用来区分"插件配置对了"和"NovelAI真的认这个token"。
        返回 (是否有效, 说明文本)。
        """
        session = await self._get_session()
        headers = {"Authorization": f"Bearer {self.token}"}
        try:
            async with session.get(
                "https://api.novelai.net/user/subscription",
                headers=headers,
                proxy=proxy_override or self.proxy,
            ) as response:
                text = await response.text()
                if response.status == 200:
                    try:
                        import json as _json
                        data = _json.loads(text)
                        tier = data.get("tier")
                        active = data.get("active")
                        return True, f"✅ Token有效,订阅等级tier={tier},激活状态={active}"
                    except Exception:
                        return True, "✅ Token有效(账号信息解析失败,但认证通过了)"
                return False, f"❌ NovelAI返回 {response.status}: {text}"
        except aiohttp.ClientError as exc:
            return False, f"❌ 请求失败(可能是网络/代理问题,不一定是token的问题): {exc}"

    async def generate_image(self, payload: dict, proxy_override: Optional[str] = None) -> bytes:
        """proxy_override: 这一次强制用指定代理。

        调用方（main.py 的 _do_generate）刚通过梯子插件把代理开起来时，
        self.proxy 那条读取路径有 mtime 缓存，可能还没刷新到最新状态，
        所以让它把刚拿到的地址直接传进来，比再读一遍文件可靠。
        """
        session = await self._get_session()
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Referer": "https://novelai.net/",
            "Origin": "https://novelai.net",
        }
        proxy = proxy_override or self.proxy

        try:
            async with session.post(
                self.API_URL,
                json=payload,
                headers=headers,
                proxy=proxy,
            ) as response:
                if response.status != 200:
                    text = await response.text()
                    raise NovelAIAPIError(f"NovelAI返回错误({response.status}): {text}")
                data = await response.read()
        except aiohttp.ClientError as exc:
            raise NovelAIAPIError(f"NovelAI请求失败: {exc}") from exc

        try:
            return extract_zip_image(data)
        except Exception as exc:  # noqa: BLE001
            raise NovelAIAPIError(f"解析NovelAI响应失败: {exc}") from exc


def _character_center(character: CharacterPrompt) -> dict:
    x, y = position_to_float(character.position)
    return {"x": x, "y": y}


def yn_in_prompt(prompt: str, keyword: str) -> bool:
    return keyword in prompt
