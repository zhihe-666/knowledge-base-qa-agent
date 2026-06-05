"""图片处理流水线：PaddleOCR → OmniParser → Qwen-VL"""
import re
import sys
import base64
import requests
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import hashlib

# OmniParser 需要 sys.path 指向其目录
_OMNIPARSER_DIR = str(Path(__file__).parent / "OmniParser")
if _OMNIPARSER_DIR not in sys.path:
    sys.path.insert(0, _OMNIPARSER_DIR)


class ImageExtractor:
    """从 markdown 提取图片引用"""

    @staticmethod
    def extract(content: str, base_dir: Path) -> List[Dict[str, Any]]:
        """
        解析 ![alt](path) 返回图片列表
        [{path, alt, start, end}]
        """
        pattern = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
        images = []
        for match in pattern.finditer(content):
            alt = match.group(1)
            src = match.group(2)
            # 相对路径转绝对
            img_path = base_dir / src if not Path(src).is_absolute() else Path(src)
            images.append({
                "path": str(img_path),
                "alt": alt,
                "start": match.start(),
                "end": match.end(),
                "raw": match.group(0),
            })
        return images


class OCRProcessor:
    """PaddleOCR 文字提取"""

    def __init__(self):
        self.ocr = None

    def _ensure_loaded(self):
        if self.ocr is None:
            try:
                from paddleocr import PaddleOCR
                self.ocr = PaddleOCR(lang="ch", use_angle_cls=True, show_log=False)
            except ImportError:
                print("PaddleOCR 未安装，跳过 OCR")
                return False
        return True

    def process(self, image_path: str) -> Optional[Dict[str, Any]]:
        """
        返回 {text, confidence, is_text_only}
        is_text_only: 图片是否纯文字（文字密度高、无明显 UI 元素）
        """
        if not self._ensure_loaded():
            return None

        if not Path(image_path).exists():
            print(f"图片不存在: {image_path}")
            return None

        # PaddleOCR 2.x: ocr() 返回 [[box, (text, score)], ...] 列表
        result = self.ocr.ocr(image_path, cls=True)
        if not result or not result[0]:
            return {"text": "", "confidence": 0, "is_text_only": False}

        lines = result[0]
        texts = [line[1][0] for line in lines]
        scores = [line[1][1] for line in lines]

        text = "\n".join(texts)
        avg_conf = sum(scores) / len(scores) if scores else 0

        # 纯文字图：密集长文本（lines > 10 且总字符 > 200）
        # UI 截图：文字短且分散
        is_text_only = len(texts) > 10 and len(text) > 200 and avg_conf > 0.85

        return {"text": text, "confidence": avg_conf, "is_text_only": is_text_only}


class OmniParserProcessor:
    """OmniParser V2 UI 元素检测"""

    def __init__(self, config: Dict = None):
        self.config = config or {
            'som_model_path': './OmniParser/weights/icon_detect/model.pt',
            'caption_model_name': 'florence2',
            'caption_model_path': './OmniParser/weights/icon_caption_florence',
            'BOX_TRESHOLD': 0.05,
        }
        self.parser = None

    def _ensure_loaded(self):
        if self.parser is None:
            try:
                from util.omniparser import Omniparser
                self.parser = Omniparser(self.config)
            except Exception as e:
                print(f"OmniParser 加载失败: {e}")
                return False
        return True

    def process(self, image_path: str) -> Optional[List[Dict[str, Any]]]:
        """
        返回 UI 元素列表
        [{type, text, bbox: [x1,y1,x2,y2], interactivity}]
        """
        if not self._ensure_loaded():
            return None

        if not Path(image_path).exists():
            print(f"图片不存在: {image_path}")
            return None

        # 读取图片转 base64
        with open(image_path, 'rb') as f:
            image_base64 = base64.b64encode(f.read()).decode('utf-8')

        # 调用 OmniParser
        try:
            som_image_base64, parsed_content_list = self.parser.parse(image_base64)
        except Exception as e:
            print(f"OmniParser 解析失败: {e}")
            return None

        # 转换为标准格式
        elements = []
        for item in parsed_content_list:
            elem_type = item.get('type', 'icon')
            bbox = item.get('bbox', [])
            content = item.get('content', '')
            interactivity = item.get('interactivity', False)

            elements.append({
                'type': elem_type,
                'text': content,
                'bbox': bbox,  # [x1, y1, x2, y2] ratio
                'interactivity': interactivity,
            })

        return elements


class VLMProcessor:
    """Qwen-VL 语义描述（ollama 接入）"""

    def __init__(self, model: str = "qwen3-vl:4b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url

    def process(
        self,
        image_path: str,
        ocr_text: str = "",
        ui_elements: List[Dict] = None,
    ) -> Optional[str]:
        """返回图片语义描述"""
        if not Path(image_path).exists():
            print(f"图片不存在: {image_path}")
            return None

        # 图片转 base64
        with open(image_path, 'rb') as f:
            image_base64 = base64.b64encode(f.read()).decode('utf-8')

        # 构建 prompt
        element_desc = ""
        if ui_elements:
            element_desc = "UI元素: " + ", ".join(
                f"{e.get('type', '元素')}'{e.get('text', '')}'" for e in ui_elements
            )

        prompt = f"请描述这张图片。OCR文字: {ocr_text[:200]}。{element_desc}"

        # 调 ollama API
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt, "images": [image_base64]}],
                    "stream": False,
                },
                timeout=180,
            )
            response.raise_for_status()
            return response.json()["message"]["content"]
        except requests.exceptions.RequestException as e:
            print(f"ollama 请求失败: {e}")
            return None
        except (KeyError, ValueError) as e:
            print(f"ollama 响应解析失败: {e}")
            return None


class ImagePipeline:
    """图片处理流水线编排"""

    def __init__(self, omniparser_config: Dict = None):
        self.ocr = OCRProcessor()
        self.omni_parser = OmniParserProcessor(omniparser_config)
        self.vlm = VLMProcessor()

    def process_image(self, image_path: str) -> Dict[str, Any]:
        """
        返回:
        {
          is_text_only: bool,
          ocr_text: str,
          ui_elements: list,
          vl_description: str,
          augmented_text: str
        }
        """
        # 1. OmniParser 检测 UI 元素（先跑，避 Paddle 内存冲突）
        ui_elements = self.omni_parser.process(image_path) or []

        # 2. PaddleOCR
        ocr_result = self.ocr.process(image_path)
        if ocr_result is None:
            return {"error": "OCR 失败", "augmented_text": ""}

        ocr_text = ocr_result["text"]

        # 纯文字图判定：无 UI 元素 + OCR 文字密集
        is_text_only = not ui_elements and len(ocr_text) > 200

        # 纯文字图片：直接返回 OCR 文字
        if is_text_only:
            return {
                "is_text_only": True,
                "ocr_text": ocr_text,
                "ui_elements": [],
                "vl_description": "",
                "augmented_text": f"[图片文字: {ocr_text}]",
            }

        # 3. Qwen-VL（结合 OCR + 元素列表）
        vl_description = self.vlm.process(image_path, ocr_text, ui_elements) or ""

        # 4. 拼接增强文本
        element_list = ""
        if ui_elements:
            element_list = "[UI元素: " + ", ".join(
                f"{e.get('type', '')}'{e.get('text', '')}'@{e.get('bbox', [])}"
                for e in ui_elements
            ) + "]"

        augmented = f"{element_list}[描述: {vl_description}]"

        return {
            "is_text_only": False,
            "ocr_text": ocr_text,
            "ui_elements": ui_elements,
            "vl_description": vl_description,
            "augmented_text": augmented,
        }

    def process_markdown(self, content: str, base_dir: Path) -> Tuple[str, List[Dict]]:
        """
        处理 markdown 中所有图片，返回 (增强 markdown, UI 元素列表)
        """
        images = ImageExtractor.extract(content, base_dir)
        if not images:
            return content, []

        all_ui_elements = []
        # 从后往前替换，避免 offset 偏移
        for img in reversed(images):
            result = self.process_image(img["path"])
            if "error" in result:
                continue

            augmented = result["augmented_text"]
            if augmented:
                # 替换图片占位符
                content = content[:img["start"]] + augmented + content[img["end"]:]

            # 收集 UI 元素（存 SQLite）
            if not result["is_text_only"] and result["ui_elements"]:
                for elem in result["ui_elements"]:
                    all_ui_elements.append({
                        "source": str(base_dir),
                        "image_path": img["path"],
                        "element_type": elem.get("type", ""),
                        "element_text": elem.get("text", ""),
                        "bbox": str(elem.get("bbox", [])),
                        "ocr_text": result["ocr_text"],
                    })

        return content, all_ui_elements
