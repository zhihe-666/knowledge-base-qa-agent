"""测试 OmniParser V2 集成"""
import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "OmniParser"))

import base64
from PIL import Image

def test_omniparser():
    """直接调用 OmniParser 解析测试图片"""
    from util.omniparser import Omniparser

    config = {
        'som_model_path': 'OmniParser/weights/icon_detect/model.pt',
        'caption_model_name': 'florence2',
        'caption_model_path': 'OmniParser/weights/icon_caption_florence',
        'BOX_TRESHOLD': 0.05,
    }

    print("初始化 OmniParser...")
    parser = Omniparser(config)

    # 找一张测试图
    test_images = list(Path("docs").glob("**/*.png")) + list(Path("docs").glob("**/*.jpg"))
    if not test_images:
        print("docs/ 下无图片，跳过")
        return

    test_img = str(test_images[0])
    print(f"测试图片: {test_img}")

    with open(test_img, 'rb') as f:
        image_base64 = base64.b64encode(f.read()).decode('utf-8')

    print("解析中...")
    som_image_base64, parsed_content_list = parser.parse(image_base64)

    print(f"\n检测到 {len(parsed_content_list)} 个元素:")
    for i, elem in enumerate(parsed_content_list):
        print(f"  [{i}] type={elem.get('type')}  content={elem.get('content')!r}  bbox={elem.get('bbox')[:4]}  interactive={elem.get('interactivity')}")

    print(f"\nSOM 标注图 base64 长度: {len(som_image_base64)}")


def test_image_pipeline():
    """通过 ImagePipeline 测试"""
    from image_pipeline import ImagePipeline
    from config import ProjectConfig

    config = ProjectConfig()
    omniparser_config = {
        'som_model_path': config.omniparser.som_model_path,
        'caption_model_name': config.omniparser.caption_model_name,
        'caption_model_path': config.omniparser.caption_model_path,
        'BOX_TRESHOLD': config.omniparser.BOX_TRESHOLD,
    }

    pipeline = ImagePipeline(omniparser_config)

    test_images = list(Path("docs").glob("**/*.png")) + list(Path("docs").glob("**/*.jpg"))
    if not test_images:
        print("docs/ 下无图片，跳过 ImagePipeline 测试")
        return

    result = pipeline.process_image(str(test_images[0]))
    print(f"\nImagePipeline 结果:")
    print(f"  is_text_only: {result.get('is_text_only')}")
    print(f"  ocr_text: {result.get('ocr_text', '')[:100]}")
    print(f"  ui_elements: {len(result.get('ui_elements', []))} 个")
    for elem in result.get('ui_elements', []):
        print(f"    type={elem['type']}  text={elem['text']!r}  bbox={elem['bbox']}")
    print(f"  vl_description: {result.get('vl_description', '')[:100]}")
    print(f"  augmented_text: {result.get('augmented_text', '')[:200]}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", action="store_true", help="测试 ImagePipeline 集成")
    args = parser.parse_args()

    if args.pipeline:
        test_image_pipeline()
    else:
        test_omniparser()
