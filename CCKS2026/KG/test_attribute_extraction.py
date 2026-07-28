"""子任务二：跨模态属性抽取 Baseline
使用 BLIP 图像描述 + 关键词提取的两阶段轻量方案
"""
import os
import json
import requests
import torch
from PIL import Image
from io import BytesIO

# ============================================================
# 阶段1: BLIP 图像描述模型
# ============================================================
from transformers import BlipProcessor, BlipForConditionalGeneration

class ImageCaptioner:
    """使用 BLIP-base 生成图像描述"""
    
    def __init__(self, device="cuda"):
        print("Loading BLIP image captioning model...")
        model_name = "Salesforce/blip-image-captioning-base"
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=torch.float16
        ).to(device).eval()
        self.device = device
        print("BLIP loaded successfully.")
    
    def caption(self, image_path):
        """生成图像描述"""
        if image_path.startswith("http"):
            resp = requests.get(image_path, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                raise Exception(f"HTTP {resp.status_code}: {resp.text[:200]}")
            image = Image.open(BytesIO(resp.content)).convert("RGB")
        else:
            image = Image.open(image_path).convert("RGB")
        
        inputs = self.processor(image, return_tensors="pt").to(self.device, torch.float16)
        out = self.model.generate(**inputs, max_new_tokens=128)
        caption = self.processor.decode(out[0], skip_special_tokens=True)
        return caption
    
    def answer_question(self, image_path, question):
        """使用 BLIP 回答关于图像的问题 (VQA)"""
        if image_path.startswith("http"):
            image = Image.open(BytesIO(requests.get(image_path, timeout=30).content)).convert("RGB")
        else:
            image = Image.open(image_path).convert("RGB")
        
        inputs = self.processor(image, question, return_tensors="pt").to(self.device, torch.float16)
        out = self.model.generate(**inputs, max_new_tokens=128)
        answer = self.processor.decode(out[0], skip_special_tokens=True)
        return answer


# ============================================================
# 阶段2: 属性提取器
# ============================================================
class MultimodalAttributeExtractor:
    """基于 BLIP 图像理解 + 规则提取的属性抽取器"""
    
    def __init__(self, device="cuda"):
        self.captioner = ImageCaptioner(device=device)
        
        self.type_attr_map = {
            "scenic_spot": ["architectural_style", "visual_features", "landscape_type"],
            "food": ["appearance_features", "cooking_method", "taste_description"],
            "intangible_heritage": ["visual_features", "performance_style", "material_features"]
        }
        
        # 属性提取的关键词库
        self.style_keywords = {
            "chinese traditional": "中国传统建筑",
            "ancient": "古建筑",
            "traditional": "传统建筑",
            "wooden": "木结构建筑",
            "stone": "石结构建筑",
            "modern": "现代建筑",
            "temple": "寺庙建筑",
            "pagoda": "塔式建筑",
            "bridge": "桥梁建筑",
            "garden": "园林建筑",
            "water town": "水乡建筑",
            "white wall": "白墙建筑",
            "grey tile": "灰瓦建筑",
            "courtyard": "院落建筑",
            "canal": "水乡",
            "lake": "湖畔建筑",
            "mountain": "山地建筑",
            "river": "滨水建筑",
        }
        
        self.visual_keywords = {
            "white wall": "白墙",
            "grey tile": "灰瓦",
            "black tile": "黑瓦",
            "roof": "屋顶",
            "eaves": "屋檐",
            "pillar": "柱子",
            "arch": "拱门",
            "window": "窗户",
            "door": "门",
            "courtyard": "庭院",
            "water": "水域",
            "reflection": "倒影",
            "tree": "树木",
            "mountain": "山",
            "bridge": "桥",
            "path": "小路",
            "stone": "石头",
            "wood": "木材",
            "brick": "砖",
            "lantern": "灯笼",
            "carving": "雕刻",
            "decoration": "装饰",
            "tower": "塔",
            "wall": "墙",
            "stairs": "台阶",
            "pond": "池塘",
            "canal": "运河",
            "alley": "小巷",
            "street": "街道",
        }
        
        self.landscape_keywords = {
            "water town": "水乡",
            "mountain": "山地",
            "lake": "湖泊",
            "river": "河流",
            "canal": "运河",
            "village": "村落",
            "town": "城镇",
            "city": "城市",
            "garden": "园林",
            "countryside": "乡村",
            "forest": "森林",
            "coastal": "海滨",
            "ancient town": "古镇",
            "rural": "田园",
            "urban": "城市",
            "wetland": "湿地",
            "plain": "平原",
            "valley": "山谷",
            "hill": "丘陵",
        }
    
    def extract_attributes(self, entity_name, entity_type, base_attrs=None, media_paths=None):
        if base_attrs is None:
            base_attrs = {}
        if media_paths is None:
            media_paths = []
        
        target_attr_names = self.type_attr_map.get(entity_type, [])
        all_features = {}
        
        for media_path in media_paths:
            print(f"  Processing image: {media_path[:80]}...")
            
            # 生成通用描述
            caption = self.captioner.caption(media_path).lower()
            print(f"  Caption: {caption}")
            
            # 从描述中提取属性
            for attr_type in target_attr_names:
                if attr_type == "architectural_style":
                    features = self._extract_by_keywords(caption, self.style_keywords)
                elif attr_type == "visual_features":
                    features = self._extract_by_keywords(caption, self.visual_keywords)
                elif attr_type == "landscape_type":
                    features = self._extract_by_keywords(caption, self.landscape_keywords)
                else:
                    features = [caption.strip()]
                
                if attr_type not in all_features:
                    all_features[attr_type] = []
                all_features[attr_type].extend(features)
        
        # 聚合去重
        target_attrs = {}
        for attr_type in target_attr_names:
            features = all_features.get(attr_type, [])
            unique = list(dict.fromkeys(features))
            if unique:
                target_attrs[attr_type] = unique[:10]  # 限制最多10个
        
        return target_attrs
    
    def _extract_by_keywords(self, caption, keyword_map):
        """根据关键词库从描述中提取特征"""
        features = []
        caption_lower = caption.lower()
        for keyword, label in keyword_map.items():
            if keyword in caption_lower:
                features.append(label)
        return features
    
    def _parse_answer(self, answer):
        """从 BLIP 回答中提取特征词"""
        features = []
        # 按逗号、分号、句号、and 分割
        import re
        parts = re.split(r'[,;.，。；、]|\band\b', answer)
        for part in parts:
            part = part.strip().lower()
            # 过滤太短或太长的
            if 2 < len(part) < 80 and not part.startswith('a ') and not part.startswith('the '):
                features.append(part)
        
        if not features:
            features = [answer.strip()]
        
        return features


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("CCKS 2026 子任务二：跨模态属性抽取 Baseline 测试")
    print("=" * 60)
    
    try:
        extractor = MultimodalAttributeExtractor()
        
        test_cases = [
            {
                "entity_name": "宏村",
                "entity_type": "scenic_spot",
                "base_attrs": {"location": "安徽省黄山市黟县", "established": "北宋"},
                "media_paths": [
                    # 中国古建筑水乡图片
                    "https://images.unsplash.com/photo-1537531383496-f4749b88b535?w=800"
                ]
            }
        ]
        
        results = []
        for i, test_case in enumerate(test_cases):
            print(f"\n{'='*40}")
            print(f"Test Case {i+1}: {test_case['entity_name']} ({test_case['entity_type']})")
            print(f"{'='*40}")
            
            try:
                target_attrs = extractor.extract_attributes(**test_case)
                print(f"\nExtracted Attributes:")
                print(json.dumps(target_attrs, ensure_ascii=False, indent=2))
                results.append({"entity": test_case["entity_name"], "result": "success", "attrs": target_attrs})
            except Exception as e:
                print(f"\nError: {e}")
                import traceback
                traceback.print_exc()
                results.append({"entity": test_case["entity_name"], "result": "error", "error": str(e)})
        
        print(f"\n{'='*60}")
        print("Summary:")
        for r in results:
            status = "OK" if r["result"] == "success" else "FAIL"
            print(f"  [{status}] {r['entity']}")
        
    except Exception as e:
        print(f"\nInitialization Error: {e}")
        import traceback
        traceback.print_exc()