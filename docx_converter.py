"""DOCX 转 Markdown：提取文本 + 嵌入图片"""
import base64
import re
from pathlib import Path
from typing import Tuple, List, Dict, Any
from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT


class DocxConverter:
    """DOCX → Markdown 转换器"""

    def convert(self, docx_path: Path) -> Tuple[str, List[Dict[str, Any]]]:
        """
        返回 (markdown_content, images_list)
        images_list: [{path, base64, alt}]
        """
        if not docx_path.exists():
            print(f"DOCX 不存在: {docx_path}")
            return "", []

        doc = Document(str(docx_path))

        # 图片统一存 docs/images/ 目录
        images_dir = docx_path.parent / "images"
        images_dir.mkdir(exist_ok=True)

        markdown_lines = []
        images_list = []
        image_index = 0

        # 遍历文档元素
        for element in doc.element.body:
            tag = element.tag.split('}')[-1] if '}' in element.tag else element.tag

            if tag == 'p':
                # 段落处理
                para_text, para_images = self._process_paragraph(
                    element, doc, images_dir, images_list, image_index
                )
                image_index += len(para_images)
                if para_text:
                    markdown_lines.append(para_text)

            elif tag == 'tbl':
                # 表格处理
                table_md = self._process_table(element, doc)
                if table_md:
                    markdown_lines.append(table_md)

            else:
                # 其他元素（画布等）尝试提取文本
                text = self._extract_text(element)
                if text:
                    markdown_lines.append(text)

        markdown_content = "\n\n".join(markdown_lines)
        return markdown_content, images_list

    def _process_paragraph(
        self,
        element,
        doc: Document,
        images_dir: Path,
        images_list: List[Dict],
        start_index: int
    ) -> Tuple[str, List[Dict]]:
        """处理段落，提取文本和图片"""
        para_text_parts = []
        para_images = []

        # 检查是否是标题
        pPr = element.find('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pPr')
        is_heading = False
        heading_level = 1

        if pPr is not None:
            pStyle = pPr.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pStyle')
            if pStyle is not None:
                style_val = pStyle.get('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val', '')
                # 飞书 heading 样式：Heading1, Heading2...
                if 'Heading' in style_val:
                    is_heading = True
                    try:
                        heading_level = int(style_val.replace('Heading', ''))
                    except ValueError:
                        heading_level = 1

        # 遍历 run
        for run in element.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}r'):
            # 文本
            t = run.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t')
            if t is not None and t.text:
                para_text_parts.append(t.text)

            # 图片
            drawing = run.find('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}drawing')
            if drawing is not None:
                img_info = self._extract_image(drawing, doc, images_dir, len(images_list))
                if img_info:
                    images_list.append(img_info)
                    para_images.append(img_info)
                    # markdown 图片引用
                    rel_path = str(Path(img_info['path']).name)
                    para_text_parts.append(f"![image]({rel_path})")

        text = "".join(para_text_parts)

        # 标题加 #
        if is_heading and text:
            text = "#" * heading_level + " " + text

        return text, para_images

    def _extract_image(
        self,
        drawing,
        doc: Document,
        images_dir: Path,
        index: int
    ) -> Dict[str, Any]:
        """从 drawing 元素提取图片"""
        # 找 blipFill -> blip
        blip = drawing.find('.//{http://schemas.openxmlformats.org/drawingml/2006/main}blip')
        if blip is None:
            return None

        # 获取图片 rId
        embed = blip.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')
        if not embed:
            return None

        # 通过 rId 获取图片
        try:
            rel = doc.part.rels[embed]
            image_part = rel.target_part
            image_bytes = image_part.blob

            # 保存图片
            img_filename = f"image_{index}.png"
            img_path = images_dir / img_filename
            img_path.write_bytes(image_bytes)

            # 转 base64
            image_base64 = base64.b64encode(image_bytes).decode('utf-8')

            return {
                'path': str(img_path),
                'base64': image_base64,
                'alt': f'image_{index}',
            }
        except Exception as e:
            print(f"图片提取失败: {e}")
            return None

    def _process_table(self, element, doc: Document) -> str:
        """处理表格"""
        rows = element.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tr')
        if not rows:
            return ""

        table_lines = []

        for i, row in enumerate(rows):
            cells = row.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tc')
            cell_texts = []
            for cell in cells:
                # 提取单元格文本
                texts = []
                for p in cell.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p'):
                    for t in p.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'):
                        if t.text:
                            texts.append(t.text)
                cell_texts.append(" ".join(texts))

            row_md = "| " + " | ".join(cell_texts) + " |"
            table_lines.append(row_md)

            # 第一行后加分隔线
            if i == 0:
                separator = "| " + " | ".join(["---"] * len(cell_texts)) + " |"
                table_lines.append(separator)

        return "\n".join(table_lines)

    def _extract_text(self, element) -> str:
        """通用文本提取"""
        texts = []
        for t in element.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'):
            if t.text:
                texts.append(t.text)
        return " ".join(texts)
