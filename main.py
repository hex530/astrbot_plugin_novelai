"""
astrbot_plugin_novelai
NovelAI 生图插件(熙熙自己的版本)

核心生成逻辑(nai_api.py / nai_models.py / constants.py / parser.py / image_utils.py)
沿用自参考插件 astrbot_plugin_novelai_img_generation(作者 NeoBerekov,已修复其中两个bug),
这部分是已经调通的NovelAI API细节,直接复用避免重新踩坑。
配置(AstrBot WebUI) / 指令 / 权限 / 自然语言扩写(用陆渊自己的模型) / 梯子代理联动
都是重新写的。
"""

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Optional

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Image
from astrbot.api.star import Context, Star, register
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.star.star_tools import StarTools

from .access_control import AccessControl
from .constants import MODELS
from .image_utils import save_image_from_bytes, prepare_base_image, prepare_character_reference_image
from .ladder_client import ladder as ladder_lease, get_status as ladder_status
from .nai_api import NovelAIAPI, NovelAIAPIError
from . import webui as _webui
from .nl_expand import expand_prompt
from .parser import ParseError, parse_generation_message

LOG = "[NovelAI]"


@register("astrbot_plugin_novelai", "熙熙", "NovelAI 生图插件", "1.1.3")
class NovelAIPlugin(Star):
    def __init__(self, context: Context, config=None):
        super().__init__(context)
        self.config = config or {}

        try:
            self.data_dir = Path(StarTools.get_data_dir("astrbot_plugin_novelai"))
        except Exception:
            self.data_dir = Path("data/astrbot_plugin_novelai")
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.access = AccessControl(
            storage_path=str(self.data_dir / "quota.json"),
            default_daily_limit=int(self.config.get("default_daily_limit", 20) or 20),
        )

        save_path = (self.config.get("image_save_path") or "").strip()
        self.image_save_dir = Path(save_path) if save_path else (self.data_dir / "outputs")
        self.image_save_dir.mkdir(parents=True, exist_ok=True)

        self.appearances_path = self.data_dir / "appearances.json"
        self.appearance_ref_dir = self.data_dir / "appearance_refs"
        self.appearance_ref_dir.mkdir(parents=True, exist_ok=True)
        self.appearances = self._load_appearances()
        self.last_image: dict = {}  # qq -> 上一张生成出来的图片路径,只有显式"接着画"才会用到

        self.nai_api: Optional[NovelAIAPI] = None
        self._init_error: Optional[str] = None
        self._init_api()

        self._register_web_api()

        logger.info(f"{LOG} 插件已加载,默认模型: {self._default_model()}")

    def _init_api(self):
        self._init_error = None
        token = (self.config.get("ai_token") or "").strip()
        # 防御性处理: 自动去掉误粘贴的 "Bearer " 前缀,以及首尾/中间换行空格
        if token.lower().startswith("bearer "):
            token = token[len("bearer "):].strip()
        token = "".join(token.split())
        if not token:
            self.nai_api = None
            self._init_error = "未配置 NovelAI Token,请去插件配置里填"
            return
        try:
            self.nai_api = NovelAIAPI(
                token,
                proxy=(self.config.get("proxy") or "").strip() or None,
                quality_words=self.config.get("quality_words", "best quality, masterpiece"),
                preset_uc=self.config.get("preset_uc", ""),
            )
        except NovelAIAPIError as e:
            self.nai_api = None
            self._init_error = str(e)
            logger.error(f"{LOG} 初始化失败: {e}")

    def _is_admin(self, qq: str) -> bool:
        admin_list = self.config.get("admin_qq_list", []) or []
        return str(qq) in [str(a) for a in admin_list]

    async def _check_and_consume_quota(self, qq: str) -> tuple:
        """返回 (是否允许, 不允许时的提示文本)。管理员和"额度=0"都视为不限制。"""
        if self._is_admin(qq):
            return True, ""

        try:
            limit = int(self.config.get("default_daily_limit", 20) or 0)
        except Exception:
            limit = 20
        if limit <= 0:
            return True, ""

        if not await self.access.check_permission(qq):
            await self.access.add_to_whitelist(qq, limit=limit)

        ok = await self.access.check_quota(qq)
        if not ok:
            return False, f"今天的生成次数已经用完啦(每日上限{limit}次),明天再来吧~"
        await self.access.consume_quota(qq)
        return True, ""

    def _default_model(self) -> str:
        model = (self.config.get("default_model") or "").strip()
        return model if model in MODELS else "nai-diffusion-4-5-curated"

    async def _image_component_to_path(self, img) -> Optional[str]:
        """把一个Image组件转成本地文件路径。"""
        try:
            if img.file and img.file.startswith("base64://"):
                import base64
                import io
                import uuid
                from PIL import Image as PILImage
                img_bytes = base64.b64decode(img.file.removeprefix("base64://"))
                tmp_path = self.data_dir / f"tmp_base_image_{uuid.uuid4().hex}.png"
                PILImage.open(io.BytesIO(img_bytes)).convert("RGB").save(tmp_path)
                return str(tmp_path)
            if img.file and img.file.startswith("file:///"):
                return img.file.replace("file:///", "")
            if img.file and os.path.exists(img.file):
                return img.file
            return await img.convert_to_file_path()
        except Exception as e:
            logger.warning(f"{LOG} 提取图片失败: {e}")
            return None

    async def _extract_base_image(self, event: AstrMessageEvent) -> Optional[str]:
        """从消息里找直接附带的图片,统一转成本地文件路径。
        只认当前这条消息里直接带的图,不会去猜"引用回复"的老消息(测试发现不可靠,已移除)。
        没有图片返回None。
        """
        try:
            components = event.get_messages()
        except Exception:
            components = []
        images = [comp for comp in components if isinstance(comp, Image)]
        if not images:
            return None
        return await self._image_component_to_path(images[0])

    def _load_appearances(self) -> dict:
        if self.appearances_path.exists():
            try:
                import json
                with open(self.appearances_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # 兼容旧版本(纯字符串)格式,自动升级成 {"prompt":..., "ref_image":...}
                for k, v in list(data.items()):
                    if isinstance(v, str):
                        data[k] = {"prompt": v, "ref_image": None}
                return data
            except Exception as e:
                logger.warning(f"{LOG} 样貌预设读取失败,已重置: {e}")
        return {}

    def _save_appearances(self):
        try:
            import json
            with open(self.appearances_path, "w", encoding="utf-8") as f:
                json.dump(self.appearances, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"{LOG} 样貌预设保存失败: {e}")

    def _resolve_skip_artist(self, text: str) -> tuple:
        """检测"纯净"开头,表示这次不要自动加默认画师串。
        返回 (去掉标记后的文本, 是否跳过画师串)。
        """
        text = (text or "").strip()
        if text.startswith("纯净"):
            return text[len("纯净"):].strip(), True
        return text, False

    def _resolve_continue(self, qq: str, text: str) -> tuple:
        """检测"接着"/"继续"开头,显式表示要在上一张生成图的基础上继续画。
        返回 (去掉前缀后的文本, 要用作图生图底图的路径或None)。
        默认(不写这两个词)永远是全新生成,不会受之前任何图片影响。
        """
        text = (text or "").strip()
        for kw in ("接着", "继续"):
            if text.startswith(kw):
                rest = text[len(kw):].strip()
                last = self.last_image.get(qq)
                if not last or not os.path.exists(last):
                    return rest, None
                return rest, last
        return text, None

    def _resolve_appearance(self, text: str) -> tuple:
        """支持用 @名称 引用一个保存好的固定样貌预设,自动展开成提示词,
        如果这个预设还存了参考图,会一起返回图片路径(用于角色参考)。
        返回 (展开后的文本, 参考图路径或None)。
        """
        text = (text or "").strip()
        if text.startswith("@"):
            parts = text[1:].split(maxsplit=1)
            if parts:
                name = parts[0]
                rest = parts[1] if len(parts) > 1 else ""
                entry = self.appearances.get(name)
                if entry:
                    prompt = entry.get("prompt", "")
                    ref_image = entry.get("ref_image")
                    combined = f"{prompt}, {rest}" if rest else prompt
                    return combined, ref_image
        return text, None

    def _apply_artist_string(self, prompt: str) -> str:
        artist = (self.config.get("default_artist_string") or "").strip()
        if not artist:
            return prompt
        if not prompt:
            return artist
        return f"{artist}, {prompt}"

    # ══════════════════════════════════════════════════════════════
    # WebUI 控制台
    # ══════════════════════════════════════════════════════════════

    def _register_web_api(self):
        reg = getattr(self.context, "register_web_api", None)
        if not callable(reg):
            logger.warning(f"{LOG} 当前 AstrBot 版本不支持插件 Pages，控制台不可用（配置仍可在插件配置里改）")
            return
        P = "astrbot_plugin_novelai"
        routes = [
            ("state",              self._api_state,        ["GET"],  "读取配置和概况"),
            ("schema",             self._api_schema,       ["GET"],  "读取配置项定义"),
            ("config/save",        self._api_config_save,  ["POST"], "保存配置"),
            ("diagnose",           self._api_diagnose,     ["POST"], "连通性诊断"),
            ("appearances",        self._api_appearances,  ["GET"],  "角色形象列表"),
            ("appearance/save",    self._api_appear_save,  ["POST"], "新增/修改角色形象"),
            ("appearance/delete",  self._api_appear_del,   ["POST"], "删除角色形象"),
            ("history",            self._api_history,      ["GET"],  "生图记录"),
            ("history/clear",      self._api_history_clear,["POST"], "清空生图记录"),
        ]
        ok = 0
        for path, handler, methods, desc in routes:
            try:
                reg(f"/{P}/{path}", handler, methods, desc)
                ok += 1
            except Exception as e:
                logger.warning(f"{LOG} 注册接口 /{path} 失败: {e}")
        logger.info(f"{LOG} 控制台已就绪（{ok}/{len(routes)} 个接口）")

    @staticmethod
    def _guard(fn):
        """给每个 Web API handler 套一层兜底。

        没有它的时候，handler 里任何一个未捕获异常都会被上层变成一句
        "Internal server error"——页面上只看得到这七个字，既不知道是哪个接口、
        也不知道错在哪一行，只能去翻服务器日志。（真机上就是这么卡住的：
        /state 里一句 MODELS.keys() 写错，表现出来就是控制台整个打不开。）
        现在把异常类型、消息和 traceback 最后几行一起回给前端，页面直接显示。
        """
        import functools, traceback

        @functools.wraps(fn)
        async def wrapper(self, *a, **kw):
            try:
                return await fn(self, *a, **kw)
            except Exception as e:
                tb = traceback.format_exc().strip().splitlines()
                tail = " | ".join(x.strip() for x in tb[-3:])
                logger.error(f"{LOG} 接口 {fn.__name__} 异常: {e}", exc_info=True)
                return NovelAIPlugin._err(
                    f"{fn.__name__} 出错了 → {type(e).__name__}: {e}（{tail}）", 500)
        return wrapper

    @staticmethod
    def _ok(**kw):
        from quart import jsonify
        return jsonify(dict(ok=True, **kw))

    @staticmethod
    def _err(msg, code=400):
        """错误响应。

        用官方约定的 {"status":"error","message":...} 形状，而且**返回 200**：
        bridge 的规则是「HTTP 失败 → reject 成一个 Error」，但那个 Error 的 message
        不保证带上我们的 body，前端只能看到含糊的失败提示。
        返回 200 + status:error 时，bridge 同样 reject，但 message 就是我们写的这句话，
        前端 catch 到的就是人话。
        """
        from quart import jsonify
        return jsonify({"status": "error", "message": str(msg), "ok": False, "error": str(msg)})

    @staticmethod
    async def _body() -> dict:
        from quart import request
        try:
            return await request.get_json(force=True, silent=True) or {}
        except Exception:
            return {}

    # 控制台可改的配置项 = schema 里的全部。
    # 原来手写了 10 项，漏掉了管理员列表 / 自然语言扩写 / AI 自主画图 / 保存路径这 4~5 项，
    # 而且每加一个配置项都要回来改这个元组，很容易再漏。现在直接以 schema 为准。
    # _SECRET 里的项读取时打码，页面提交空字符串表示"不改"，
    # 避免打码后的值被回写覆盖掉真 Token。
    _SECRET = ("ai_token",)

    def _schema_dict(self) -> dict:
        """读插件自己的 _conf_schema.json。失败返回空 dict（页面会退回只显示已知项）。"""
        try:
            path = Path(__file__).parent / "_conf_schema.json"
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"{LOG} 读取 _conf_schema.json 失败: {e}")
            return {}

    @property
    def _EDITABLE(self) -> tuple:
        keys = tuple(self._schema_dict().keys())
        return keys if keys else (
            "ai_token", "proxy", "auto_ladder", "ladder_wait_seconds",
            "default_model", "default_resolution", "default_artist_string",
            "quality_words", "preset_uc", "default_daily_limit",
        )

    @_guard
    async def _api_schema(self):
        return self._ok(schema=self._schema_dict())

    @_guard
    async def _api_state(self):
        cfg = {}
        for k in self._EDITABLE:
            v = self.config.get(k)
            if k in self._SECRET:
                v = self._mask_secret(str(v or ""))
            elif isinstance(v, list):
                v = ", ".join(str(x) for x in v)   # 列表用逗号分隔的文本呈现，好填
            cfg[k] = v
        st = ladder_status()
        return self._ok(
            config=cfg,
            # MODELS 是 list 不是 dict —— 插件其它地方用的都是 `model in MODELS`。
            # 之前这里写 MODELS.keys() 直接 AttributeError，导致 /state 接口 500，
            # 控制台一打开就是 "Internal server error"。
            models=list(MODELS),
            ladder={
                "installed": st.get("installed"),
                "enabled": st.get("enabled"),
                "node": st.get("active_node"),
                "proxy": st.get("proxy_url"),
            },
            counts={
                "appearances": len(self.appearances),
                "history": len(_webui.load_history(self.data_dir)),
            },
            init_error=self._init_error or "",
        )

    @staticmethod
    def _coerce(v, typ: str):
        """按 schema 声明的类型把页面提交的值转成正确的 Python 类型。

        页面上 list 类型是用逗号分隔的文本框填的（多字段表单在手机上根本渲染不出来，
        这是 ladder 插件 v1 踩过的坑），所以这里要把字符串切回列表。
        数字类型同理：<input type=number> 传上来可能是字符串。"""
        try:
            if typ == "list":
                if isinstance(v, list):
                    return [str(x).strip() for x in v if str(x).strip()]
                return [x.strip() for x in str(v or "").replace("，", ",").split(",") if x.strip()]
            if typ == "bool":
                return bool(v) if not isinstance(v, str) else v.strip().lower() in ("1", "true", "on", "yes")
            if typ == "int":
                return int(float(v)) if str(v).strip() != "" else 0
            if typ == "float":
                return float(v) if str(v).strip() != "" else 0.0
        except (TypeError, ValueError):
            return v
        return v

    @staticmethod
    def _mask_secret(v: str) -> str:
        if not v:
            return ""
        return f"{v[:6]}...{v[-4:]}（{len(v)}位）" if len(v) > 12 else "（已填，太短，像是没复制全）"

    @_guard
    async def _api_config_save(self):
        body = await self._body()
        data = body.get("config", body)
        schema = self._schema_dict()
        editable = set(self._EDITABLE)
        changed = []
        for k, v in (data or {}).items():
            if k not in editable:
                continue
            # 敏感项：提交空字符串 = 不改（页面拿到的是打码值，不能直接回写）
            if k in self._SECRET and not str(v or "").strip():
                continue
            self.config[k] = self._coerce(v, (schema.get(k) or {}).get("type"))
            changed.append(k)
        try:
            self.config.save_config()
        except Exception as e:
            return self._err(f"保存失败: {e}", 500)
        # Token / 代理变了要重建 API 客户端，否则改完还是用老的
        if any(k in ("ai_token", "proxy", "quality_words", "preset_uc") for k in changed):
            self._init_api()
        return self._ok(changed=changed, init_error=self._init_error or "")

    @_guard
    async def _api_diagnose(self):
        try:
            return self._ok(result=await _webui.run_diagnosis(self))
        except Exception as e:
            logger.error(f"{LOG} 诊断异常: {e}", exc_info=True)
            return self._err(f"诊断本身出错了: {type(e).__name__}: {e}", 500)

    @_guard
    async def _api_appearances(self):
        out = []
        for name, entry in sorted(self.appearances.items()):
            if isinstance(entry, str):
                entry = {"prompt": entry, "ref_image": None}
            ref = entry.get("ref_image")
            out.append({
                "name": name,
                "prompt": entry.get("prompt", ""),
                "note": entry.get("note", ""),
                "has_image": bool(ref and os.path.isfile(ref)),
                "thumb": _webui.thumb_data_url(ref) if ref else None,
                "updated_at": entry.get("updated_at"),
            })
        return self._ok(items=out)

    @_guard
    async def _api_appear_save(self):
        body = await self._body()
        name = _webui.safe_name(body.get("name", ""))
        if not name:
            return self._err("名字不能为空（也不能只有斜杠、冒号这类字符）")
        old_name = _webui.safe_name(body.get("old_name", ""))
        prompt = str(body.get("prompt", "") or "").strip()
        note = str(body.get("note", "") or "").strip()[:500]
        if not prompt:
            return self._err("提示词不能为空——这是画图时真正会用到的内容")

        entry = dict(self.appearances.get(old_name or name) or {})
        if isinstance(entry, str):
            entry = {"prompt": entry}
        entry["prompt"] = prompt
        entry["note"] = note
        entry["updated_at"] = int(time.time())
        entry.setdefault("ref_image", None)

        # 改名：搬走参考图，删掉旧条目
        if old_name and old_name != name and old_name in self.appearances:
            if name in self.appearances:
                return self._err(f"「{name}」已经存在了，换个名字")
            old_ref = entry.get("ref_image")
            if old_ref and os.path.isfile(old_ref):
                try:
                    dest = self.appearance_ref_dir / f"{name}.png"
                    os.replace(old_ref, dest)
                    entry["ref_image"] = str(dest)
                except Exception as e:
                    logger.warning(f"{LOG} 改名时搬移参考图失败: {e}")
            del self.appearances[old_name]

        # 新上传的参考图（data URL 或裸 base64）
        img_b64 = body.get("image_b64") or ""
        if img_b64:
            try:
                if "," in img_b64 and img_b64.strip().startswith("data:"):
                    img_b64 = img_b64.split(",", 1)[1]
                raw = base64.b64decode(img_b64)
                if len(raw) > 8 * 1024 * 1024:
                    return self._err("图片太大了（超过 8MB），先压一下再传")
                from PIL import Image as PILImage
                dest = self.appearance_ref_dir / f"{name}.png"
                with PILImage.open(io.BytesIO(raw)) as im:
                    im.convert("RGB").save(dest)
                entry["ref_image"] = str(dest)
            except Exception as e:
                return self._err(f"图片处理失败：{e}。提示词没有被保存，改完图片再试一次。")

        if body.get("remove_image"):
            ref = entry.get("ref_image")
            if ref and os.path.isfile(ref):
                try:
                    os.remove(ref)
                except Exception:
                    pass
            entry["ref_image"] = None

        self.appearances[name] = entry
        self._save_appearances()
        return self._ok(name=name)

    @_guard
    async def _api_appear_del(self):
        body = await self._body()
        name = _webui.safe_name(body.get("name", ""))
        entry = self.appearances.get(name)
        if entry is None:
            return self._err(f"没有「{name}」这个形象")
        if isinstance(entry, dict):
            ref = entry.get("ref_image")
            if ref and os.path.isfile(ref):
                try:
                    os.remove(ref)
                except Exception:
                    pass
        del self.appearances[name]
        self._save_appearances()
        return self._ok(name=name)

    @_guard
    async def _api_history(self):
        hist = _webui.load_history(self.data_dir)
        out = []
        for h in reversed(hist[-80:]):      # 新的在前
            item = dict(h)
            if item.get("file"):
                item["thumb"] = _webui.thumb_data_url(item["file"], box=72)
            out.append(item)
        return self._ok(items=out)

    @_guard
    async def _api_history_clear(self):
        _webui.append_history  # noqa - 仅为可读性保留引用
        try:
            p = _webui.history_path(self.data_dir)
            if p.exists():
                p.unlink()
        except Exception as e:
            return self._err(f"清空失败: {e}", 500)
        return self._ok()

    # ══════════════════════════════════════════════════════════════

    async def _do_generate(
        self, raw_text: str, model_override: str = "", image_path: str = "",
        character_reference_path: str = "", skip_artist: bool = False,
    ) -> str:
        """生成图片并保存到本地,返回文件路径。
        image_path 不为空时走图生图(图片内容会被重绘)。
        character_reference_path 不为空时用作角色参考(只参考外观/风格,不重绘原图构图)。
        两者可以同时为空、但不建议同时都填(NovelAI一次只认一种,这里以 image_path 优先)。
        skip_artist 为 True 时,这次不自动加默认画师串(单次跳过)。
        """
        if not self.nai_api:
            raise NovelAIAPIError(self._init_error or "NovelAI 未配置")

        try:
            default_res = (self.config.get("default_resolution") or "").strip() or "竖图"
            parsed = parse_generation_message(f"/nai {raw_text}".strip(), default_resolution=default_res)
        except ParseError as e:
            raise NovelAIAPIError(str(e))

        if not skip_artist:
            parsed.positive_prompt = self._apply_artist_string(parsed.positive_prompt)

        model = model_override or parsed.model_name or self._default_model()
        if model not in MODELS:
            raise NovelAIAPIError(f"不支持的模型: {model}")

        base_image_b64 = None
        if image_path:
            try:
                from PIL import Image as PILImage
                with PILImage.open(image_path) as im:
                    w, h = im.size
                # 底图实际尺寸(64倍数处理后)要跟生成尺寸对齐,否则图生图会报错
                from .image_utils import ensure_multiple_of_64
                parsed.width = ensure_multiple_of_64(w)
                parsed.height = ensure_multiple_of_64(h)
                base_image_b64 = prepare_base_image(image_path)
            except Exception as e:
                raise NovelAIAPIError(f"底图处理失败: {e}")

        character_reference_b64 = None
        if character_reference_path and not base_image_b64:
            try:
                character_reference_b64 = prepare_character_reference_image(character_reference_path)
            except Exception as e:
                raise NovelAIAPIError(f"角色参考图处理失败: {e}")

        payload, seed = self.nai_api.build_payload(
            parsed, model=model, base_image=base_image_b64, character_reference=character_reference_b64,
        )

        # ── 自动开梯子 ──────────────────────────────────────────────────────
        # NovelAI 在国内基本必须走代理。以前这里只是"读一下梯子开没开"，
        # 没开就直连然后超时失败，得先手动 /梯子 开 才能画。
        # 现在改成：画图前写一张票，梯子插件看到票就自动开；画完（或出错）自动撕票，
        # 没人用了梯子会自己关。梯子插件没装 / 关了票机制时，行为和以前完全一样。
        #
        # 显式在配置里填了 proxy 的话，说明你有自己的代理，不去碰梯子。
        use_ladder = (
            self.config.get("auto_ladder", True)
            and not (self.config.get("proxy") or "").strip()
        )

        proxy = None
        try:
            if not use_ladder:
                image_bytes = await self.nai_api.generate_image(payload)
            else:
                timeout = float(self.config.get("ladder_wait_seconds", 45) or 45)
                async with ladder_lease("novelai", ttl=300, timeout=timeout,
                                        reason="NovelAI 生图") as proxy:
                    if not proxy:
                        logger.warning(
                            f"{LOG} 没能拿到梯子代理（没装梯子插件 / 没配订阅 / 启动超时），本次直连尝试。"
                            f"如果一直失败，先用「梯子 状态」看看。"
                        )
                    # 拿到了就让 NovelAIAPI 这一次用这个代理。
                    # nai_api 的 proxy 属性本来就会实时读梯子状态，这里显式传一次更稳，
                    # 免得刚开启的瞬间它的 mtime 缓存还没刷新。
                    image_bytes = await self.nai_api.generate_image(payload, proxy_override=proxy)
        except Exception as e:
            # 失败也要记一条。排查时"什么时候、用什么提示词、走没走代理、报了什么错"
            # 这四样凑在一起才有用，光看聊天窗里那句报错定位不了问题。
            _webui.append_history(self.data_dir, {
                "ok": False, "ts": time.time(), "model": model, "seed": seed,
                "prompt": (parsed.positive_prompt or "")[:300],
                "error": f"{type(e).__name__}: {e}"[:300],
                "proxy_used": bool(proxy),
                "mode": "图生图" if base_image_b64 else ("角色参考" if character_reference_b64 else "文生图"),
            })
            raise

        filename = f"{time.strftime('%Y%m%d_%H%M%S')}_{model}_{seed}.png"
        file_path = self.image_save_dir / filename
        save_image_from_bytes(image_bytes, str(file_path))
        _webui.append_history(self.data_dir, {
            "ok": True, "ts": time.time(), "model": model, "seed": seed,
            "prompt": (parsed.positive_prompt or "")[:300],
            "file": str(file_path),
            "proxy_used": bool(proxy),
            "mode": "图生图" if base_image_b64 else ("角色参考" if character_reference_b64 else "文生图"),
        })
        return str(file_path)

    # ==================== 指令 ====================

    @filter.command("nai")
    async def cmd_nai(self, event: AstrMessageEvent, text: str = ""):
        """直接用提示词生成图片。用法: /nai 提示词 (支持高级语法,看 /naihelp)
        默认每次都是全新生成。要接着上一张图继续画,在前面加"接着"或"继续"。"""
        qq = str(event.get_sender_id())
        if not text.strip():
            yield event.plain_result("用法: /nai <提示词>  比如: /nai 1girl, cat ears, school uniform")
            return

        text, continue_image_path = self._resolve_continue(qq, text)
        text, skip_artist = self._resolve_skip_artist(text)
        text, char_ref_path = self._resolve_appearance(text)

        allowed, msg = await self._check_and_consume_quota(qq)
        if not allowed:
            yield event.plain_result(f"❌ {msg}")
            return

        attached_image_path = await self._extract_base_image(event)
        image_path = attached_image_path or continue_image_path

        if attached_image_path:
            tip = "🖼️ 检测到附图,正在按图生图模式生成,稍等~"
        elif continue_image_path:
            tip = "🔁 接着上一张继续画,稍等~"
        else:
            tip = "🎨 收到,正在生成,稍等~"
        yield event.plain_result(tip)

        try:
            file_path = await self._do_generate(
                text, image_path=image_path or "", character_reference_path=char_ref_path or "",
                skip_artist=skip_artist,
            )
            self.last_image[qq] = file_path
            chain = MessageChain()
            chain.chain.append(Image.fromFileSystem(file_path))
            await event.send(chain)
        except NovelAIAPIError as e:
            yield event.plain_result(f"❌ 生成失败: {e}")
        except Exception as e:
            logger.error(f"{LOG} 生成异常: {e}", exc_info=True)
            yield event.plain_result(f"❌ 生成出错了: {e}")

    @filter.command("nainl")
    async def cmd_nainl(self, event: AstrMessageEvent, text: str = ""):
        """用中文/自然语言描述生成图片,自动转换成英文提示词。用法: /nainl 一个穿水手服的猫耳女孩"""
        if not self.config.get("nl_enabled", True):
            yield event.plain_result("自然语言生成功能当前没有开启")
            return

        qq = str(event.get_sender_id())
        if not text.strip():
            yield event.plain_result("用法: /nainl <中文描述>  比如: /nainl 一个穿水手服的猫耳女孩,在樱花树下")
            return

        allowed, msg = await self._check_and_consume_quota(qq)
        if not allowed:
            yield event.plain_result(f"❌ {msg}")
            return

        yield event.plain_result("📝 正在转换提示词,稍等~")
        text, continue_image_path = self._resolve_continue(qq, text)
        text, skip_artist = self._resolve_skip_artist(text)

        preset_prompt = ""
        char_ref_path = None
        nl_text = text.strip()
        if nl_text.startswith("@"):
            parts = nl_text[1:].split(maxsplit=1)
            if parts and parts[0] in self.appearances:
                entry = self.appearances[parts[0]]
                preset_prompt = entry.get("prompt", "")
                char_ref_path = entry.get("ref_image")
                nl_text = parts[1] if len(parts) > 1 else ""

        provider_id = (self.config.get("nl_provider_id") or "").strip()
        expanded = await expand_prompt(self.context, nl_text, provider_id) if nl_text.strip() else ""
        if preset_prompt and expanded:
            final_prompt = f"{preset_prompt}, {expanded}"
        else:
            final_prompt = preset_prompt or expanded or text

        attached_image_path = await self._extract_base_image(event)
        image_path = attached_image_path or continue_image_path
        if attached_image_path:
            tip = "检测到附图,按图生图模式生成,"
        elif continue_image_path:
            tip = "接着上一张继续画,"
        else:
            tip = ""
        yield event.plain_result(f"🎨 提示词: {final_prompt}\n{tip}正在生成,稍等~")
        try:
            file_path = await self._do_generate(
                final_prompt, image_path=image_path or "", character_reference_path=char_ref_path or "",
                skip_artist=skip_artist,
            )
            self.last_image[qq] = file_path
            chain = MessageChain()
            chain.chain.append(Image.fromFileSystem(file_path))
            await event.send(chain)
        except NovelAIAPIError as e:
            yield event.plain_result(f"❌ 生成失败: {e}")
        except Exception as e:
            logger.error(f"{LOG} 生成异常: {e}", exc_info=True)
            yield event.plain_result(f"❌ 生成出错了: {e}")

    @filter.command("nai清空参考")
    async def cmd_nai_clear_continue(self, event: AstrMessageEvent):
        """清空"接着画"用的参考图记录,清空后下次直接说"接着"也不会再延续之前的图"""
        qq = str(event.get_sender_id())
        if qq in self.last_image:
            del self.last_image[qq]
            yield event.plain_result("✅ 已清空,下次生成会是全新的")
        else:
            yield event.plain_result("本来就没有记录任何图,不用清")

    @filter.command("nai样貌")
    async def cmd_nai_appearance(self, event: AstrMessageEvent, args: str = ""):
        """管理固定样貌预设。用法: /nai样貌 设置 <名称> <提示词> | 删除 <名称> | 列表 | 查看 <名称>"""
        qq = str(event.get_sender_id())
        if not self._is_admin(qq):
            yield event.plain_result("❌ 只有管理员可以管理样貌预设")
            return

        parts = args.strip().split(maxsplit=2)
        action = parts[0] if parts else ""

        if action in ("", "帮助"):
            yield event.plain_result(
                "用法:\n"
                "/nai样貌 设置 <名称> <提示词>\n"
                "/nai样貌 删除 <名称>\n"
                "/nai样貌 列表\n"
                "/nai样貌 查看 <名称>\n"
                "生成时引用: /nai @名称 场景描述  或  /nainl @名称 场景描述"
            )
            return

        if action == "列表":
            if not self.appearances:
                yield event.plain_result("还没有保存任何样貌预设")
                return
            lines = ["📚 样貌预设列表:"]
            for k, v in self.appearances.items():
                has_ref = "🖼️有参考图" if v.get("ref_image") else ""
                lines.append(f"• {k} {has_ref}")
            yield event.plain_result("\n".join(lines))
            return

        if action == "查看" and len(parts) >= 2:
            name = parts[1]
            if name in self.appearances:
                entry = self.appearances[name]
                ref_text = "\n(附带参考图)" if entry.get("ref_image") else ""
                yield event.plain_result(f"「{name}」:\n{entry.get('prompt', '')}{ref_text}")
            else:
                yield event.plain_result(f"没有找到「{name}」")
            return

        if action == "删除" and len(parts) >= 2:
            name = parts[1]
            if name in self.appearances:
                ref_image = self.appearances[name].get("ref_image")
                if ref_image and os.path.exists(ref_image):
                    try:
                        os.remove(ref_image)
                    except Exception:
                        pass
                del self.appearances[name]
                self._save_appearances()
                yield event.plain_result(f"✅ 已删除「{name}」")
            else:
                yield event.plain_result(f"没有找到「{name}」")
            return

        if action == "设置" and len(parts) >= 3:
            name, prompt = parts[1], parts[2]
            entry = {"prompt": prompt, "ref_image": None}
            attached_image = await self._extract_base_image(event)
            if attached_image:
                try:
                    from PIL import Image as PILImage
                    dest = self.appearance_ref_dir / f"{name}.png"
                    PILImage.open(attached_image).convert("RGB").save(dest)
                    entry["ref_image"] = str(dest)
                except Exception as e:
                    yield event.plain_result(f"⚠️ 提示词保存成功,但参考图处理失败: {e}")
            self.appearances[name] = entry
            self._save_appearances()
            tip = "(含参考图)" if entry["ref_image"] else "(没有附图,只存了文字描述,以后想补图可以再发一次 /nai样貌 设置 同名指令并附图)"
            yield event.plain_result(f"✅ 已保存「{name}」的样貌{tip},以后用 @{name} 引用")
            return

        yield event.plain_result("用法不对,发 /nai样貌 帮助 看说明")

    @filter.llm_tool(name="nai_save_appearance")
    async def tool_save_appearance(self, event: AstrMessageEvent, name: str, prompt: str):
        """当你确定了某个角色的固定样貌描述、希望以后画这个角色时保持外观一致时调用,
        保存一个命名的样貌预设。比如刚生成了一张满意的图,用户说"以后阿黄都长这样"。
        如果当前消息(或者刚生成发出去的图)附带了图片,会自动连图一起存为参考图。

        Args:
            name (str): 角色名称,作为以后引用的标识
            prompt (str): 这个角色样貌的英文tag式描述(外观特征,不要包含动作/场景/背景)
        """
        entry = {"prompt": prompt, "ref_image": None}
        attached_image = await self._extract_base_image(event)
        if attached_image:
            try:
                from PIL import Image as PILImage
                dest = self.appearance_ref_dir / f"{name}.png"
                PILImage.open(attached_image).convert("RGB").save(dest)
                entry["ref_image"] = str(dest)
            except Exception as e:
                logger.warning(f"{LOG} 自动保存参考图失败: {e}")
        self.appearances[name] = entry
        self._save_appearances()
        tip = "(连参考图也存了)" if entry["ref_image"] else ""
        return f"已经记住「{name}」的样貌了{tip},以后生成图片时用 @{name} 就能套用这个固定外观"

    @filter.command("nai提供商列表")
    async def cmd_nai_providers(self, event: AstrMessageEvent):
        """列出AstrBot里所有已配置的模型提供商ID,方便复制填到"扩写提示词专用模型ID"那一栏,避免手打错字"""
        try:
            providers = self.context.get_all_providers()
        except Exception as e:
            yield event.plain_result(f"❌ 获取失败: {e}")
            return
        if not providers:
            yield event.plain_result("没有找到任何已配置的模型提供商")
            return
        lines = ["📋 可用模型提供商ID(复制ID那部分填到配置里):"]
        for p in providers:
            try:
                meta = p.meta()
                lines.append(f"• {meta.id}  (模型: {meta.model})")
            except Exception:
                lines.append(f"• {p}")
        yield event.plain_result("\n".join(lines))

    @filter.command("nai模型")
    async def cmd_nai_models(self, event: AstrMessageEvent):
        """查看可用模型列表"""
        lines = ["📋 可用模型:"]
        default = self._default_model()
        for m in MODELS:
            flag = "⭐" if m == default else "▫️"
            lines.append(f"{flag} {m}")
        yield event.plain_result("\n".join(lines))

    @filter.command("nai限额")
    async def cmd_nai_quota(self, event: AstrMessageEvent, args: str = ""):
        """管理员查看/设置某人的每日额度。用法: /nai限额 QQ号 [次数]"""
        qq = str(event.get_sender_id())
        if not self._is_admin(qq):
            yield event.plain_result("❌ 只有管理员可以用这个指令")
            return

        parts = args.strip().split()
        if not parts:
            yield event.plain_result("用法: /nai限额 <QQ号> [次数]  (不填次数则查看当前额度)")
            return

        target_qq = parts[0]
        if len(parts) == 1:
            user = self.access._get_user(target_qq) if hasattr(self.access, "_get_user") else None
            if user:
                yield event.plain_result(f"{target_qq} 当前额度: {user.remaining}/{user.daily_limit}")
            else:
                yield event.plain_result(f"{target_qq} 还没有使用记录(第一次生成时会按默认额度自动注册)")
            return

        try:
            limit = int(parts[1])
        except ValueError:
            yield event.plain_result("次数必须是数字")
            return
        await self.access.set_quota(target_qq, limit)
        yield event.plain_result(f"✅ 已将 {target_qq} 的每日额度设为 {limit}")

    @filter.command("nai验证")
    async def cmd_nai_verify(self, event: AstrMessageEvent):
        """真正去问一次NovelAI官方"这个token到底有效吗",不消耗生成次数/Anlas"""
        if not self.nai_api:
            yield event.plain_result(f"❌ 插件还没初始化好: {self._init_error}")
            return
        yield event.plain_result("🔍 正在向NovelAI官方查询账号状态,稍等~")
        # 验证也得走代理。以前这里直连，国内基本必然超时，
        # 于是显示"请求失败"，很容易被误当成 token 填错了。
        use_ladder = (self.config.get("auto_ladder", True)
                      and not (self.config.get("proxy") or "").strip())
        if use_ladder:
            timeout = float(self.config.get("ladder_wait_seconds", 45) or 45)
            async with ladder_lease("novelai", ttl=120, timeout=timeout,
                                    reason="NovelAI Token 验证") as proxy:
                ok, msg = await self.nai_api.check_token(proxy_override=proxy)
        else:
            ok, msg = await self.nai_api.check_token()
        yield event.plain_result(msg)

    @filter.command("nai状态")
    async def cmd_nai_status(self, event: AstrMessageEvent):
        """查看当前生效的配置(token会打码),用来确认WebUI填的东西有没有真的生效"""
        token = (self.config.get("ai_token") or "").strip()
        if token.lower().startswith("bearer "):
            token = token[len("bearer "):].strip()
        token = "".join(token.split())
        if token:
            masked = f"{token[:6]}...{token[-4:]}({len(token)}位)" if len(token) > 10 else "(太短,像是没填对)"
        else:
            masked = "(空,没读到任何token)"

        proxy_cfg = (self.config.get("proxy") or "").strip()
        from .nai_api import _get_ladder_proxy_url
        ladder_proxy = _get_ladder_proxy_url()
        _lst = ladder_status()
        if not _lst.get("installed"):
            ladder_line = "未检测到梯子插件"
        elif _lst.get("enabled"):
            ladder_line = f"开启中，节点 {_lst.get('active_node')}，由 {_lst.get('updated_by')} 开启"
        else:
            ladder_line = "已装但当前关闭（画图时会自动开）" if self.config.get("auto_ladder", True) \
                          else "已装但当前关闭，且自动开梯子被关了"
        artist_string = (self.config.get("default_artist_string") or "").strip()

        lines = [
            "🔍 NovelAI 插件当前状态",
            f"Token: {masked}",
            f"默认画师串: {artist_string or '(空)'}",
            f"代理(自己配的): {proxy_cfg or '(空,会用梯子兜底)'}",
            f"代理(梯子状态): {ladder_proxy or '(梯子没开/没装)'}",
            f"梯子: {ladder_line}",
            f"画图自动开梯子: {'开' if self.config.get('auto_ladder', True) else '关'}",
            f"实际会用的代理: {self.nai_api.proxy if self.nai_api else '(API未初始化)'}",
            f"默认模型: {self._default_model()}",
            f"初始化状态: {'✅ 正常' if self.nai_api else '❌ ' + (self._init_error or '未知错误')}",
        ]
        yield event.plain_result("\n".join(lines))

    @filter.command("naihelp")
    async def cmd_nai_help(self, event: AstrMessageEvent):
        """查看帮助"""
        text = (
            "🎨 NovelAI 生图插件\n"
            "/nai <提示词> - 直接生成(英文tag,逗号分隔),支持自定义分辨率如 分辨率:<1024x1536>\n"
            "/nainl <中文描述> - 自然语言生成(自动转换成英文提示词)\n"
            "默认每次都是全新生成,跟之前的图无关\n"
            "消息里附带一张图片 = 这次按图生图模式重绘这张图\n"
            "文字开头写「接着」或「继续」(比如 /nai 接着 换个发色) = 在上一张生成图的基础上继续画\n"
            "/nai清空参考 - 清掉「接着」模式记住的那张图\n"
            "文字开头写「纯净」(比如 /nai 纯净 1boy, casual) = 这次跳过默认画师串\n"
            "用 @名称 开头可以引用保存好的固定样貌,比如 /nai @陆渊 在花园里晒太阳\n"
            "/nai样貌 设置 时如果附带一张图,会连图一起存(以后引用时自动当角色参考图用,外观更稳)\n"
            "/nai样貌 - 管理固定样貌预设(发 /nai样貌 帮助 看详细用法)\n"
            "/nai模型 - 查看可用模型\n"
            "/nai提供商列表 - 查看可用的扩写模型ID(填配置时复制用)\n"
            "/nai限额 <QQ> [次数] - (管理员)查看/设置额度\n"
            "/nai状态 - 查看插件本地配置是否读取正常\n"
            "/nai验证 - 真正问NovelAI官方这个token有没有效(不耗费次数)\n"
            "另外陆渊在聊天里也可能自己判断要不要画图发给你,甚至自己记住某个角色的样貌"
        )
        yield event.plain_result(text)

    # ==================== LLM 工具(AI自主画图) ====================

    @filter.llm_tool(name="nai_generate_image")
    async def tool_generate(self, event: AstrMessageEvent, prompt: str, reason: str, continue_from_last: bool = False):
        """当你判断当前对话适合配一张图、或者用户希望你画点什么时调用,自主生成并发送一张图片。
        默认每次都是全新生成,跟之前画过的任何图无关。
        如果之前保存过某个角色的固定样貌(用 nai_save_appearance 保存的),想画那个角色时
        可以直接把 prompt 开头写成 "@角色名 后面接动作/场景描述",会自动套用保存好的外观。
        只有用户明确要求"接着上一张图改"之类的意思时,才把 continue_from_last 设为 true。

        Args:
            prompt (str): 图片的英文提示词,danbooru风格的tag,逗号分隔,描述主体/外观/动作/背景等;或者 "@角色名 场景描述" 引用保存好的样貌
            reason (str): 你想画这张图的原因,简短说明
            continue_from_last (bool): 是否在上一张生成的图基础上继续画(图生图),默认false表示全新生成
        """
        if not self.config.get("llm_tool_enabled", True):
            return "AI自主画图功能当前被关闭了"

        qq = str(event.get_sender_id())
        allowed, msg = await self._check_and_consume_quota(qq)
        if not allowed:
            return f"想画但是额度不够了: {msg}"

        try:
            prompt, char_ref_path = self._resolve_appearance(prompt)
            attached_image_path = await self._extract_base_image(event)
            continue_path = self.last_image.get(qq) if continue_from_last else None
            if continue_path and not os.path.exists(continue_path):
                continue_path = None
            image_path = attached_image_path or continue_path
            file_path = await self._do_generate(
                prompt, image_path=image_path or "", character_reference_path=char_ref_path or "",
            )
            self.last_image[qq] = file_path
        except NovelAIAPIError as e:
            return f"生成失败了: {e}"
        except Exception as e:
            logger.error(f"{LOG} llm_tool生成异常: {e}", exc_info=True)
            return f"生成出错了: {e}"

        try:
            chain = MessageChain()
            chain.chain.append(Image.fromFileSystem(file_path))
            await event.send(chain)
        except Exception as e:
            logger.error(f"{LOG} 发送图片失败: {e}")
            return "图生成好了但是发送失败了"

        return "图片已经生成并发送了,接下来正常回复用户就行,不需要再用文字描述图片内容"

    # ==================== 生命周期 ====================

    async def terminate(self):
        if self.nai_api:
            await self.nai_api.close()
        logger.info(f"{LOG} 插件已卸载")
