"""CCKS 子任务二 target_attrs 字段结构定义

每个类型（architectural_spot / artifacts / landscape）的 target_attrs 合法字段。
"""
from collections import OrderedDict

# ========== 各类型合法字段结构定义 ==========

ARCHITECTURAL_SPOT_SCHEMA = OrderedDict([
    ("architectural_type", {
        "type": dict,
        "required": True,
        "fields": OrderedDict([
            ("type_name", {
                "type": str,
                "required": True,
                "legal_values": [
                    "民居建筑", "园林建筑", "宫殿衙署", "宗教建筑",
                    "祭祀坛庙", "纪念性建筑", "近现代建筑"
                ]
            }),
            ("sub_type", {
                "type": str,
                "required": True,
                "description": "具体子类型，如: 皇家宫殿/私家园林/土楼围屋等"
            }),
        ])
    }),
    ("architectural_style", {
        "type": dict,
        "required": True,
        "fields": OrderedDict([
            ("style_name", {
                "type": str,
                "required": True,
                "legal_values": [
                    "徽派建筑", "晋派建筑", "江南园林", "藏式建筑",
                    "闽派建筑", "岭南建筑", "川西民居", "客家建筑",
                    "明清官式", "现代建筑"
                ]
            }),
            ("sub_style", {
                "type": str,
                "required": True,
                "description": "风格子类型"
            }),
        ])
    }),
    ("visual_features", {
        "type": list,
        "required": True,
        "min_items": 5,
        "item_schema": OrderedDict([
            ("visual_elements", {
                "type": str,
                "required": True,
                "legal_values": [
                    "屋顶形式", "墙体与立面", "门窗装饰", "色彩氛围",
                    "结构构架", "屋面材质", "院落空间", "彩绘装饰"
                ]
            }),
            ("specific_feature", {
                "type": str,
                "required": True,
                "description": "用2-6字中文短词描述"
            }),
        ])
    }),
])

ARTIFACTS_SCHEMA = OrderedDict([
    ("artifacts_type", {
        "type": dict,
        "required": True,
        "fields": OrderedDict([
            ("type_name", {
                "type": str,
                "required": True,
                "legal_values": [
                    "陶瓷器", "文房用具", "书画", "雕塑造像",
                    "金属器", "漆器", "家具", "玉石器"
                ]
            }),
            ("sub_type", {
                "type": str,
                "required": True,
                "description": "具体子类型，如: 唐三彩/青花瓷/印泥盒等"
            }),
        ])
    }),
    ("visual_features", {
        "type": list,
        "required": True,
        "min_items": 5,
        "item_schema": OrderedDict([
            ("visual_elements", {
                "type": str,
                "required": True,
                "legal_values": [
                    "表面工艺", "功能器型", "材质质感", "颜色主调",
                    "纹饰主题", "造型轮廓", "装饰细节"
                ]
            }),
            ("specific_feature", {
                "type": str,
                "required": True,
                "description": "用2-6字中文短词描述"
            }),
        ])
    }),
])

LANDSCAPE_SCHEMA = OrderedDict([
    ("landscape_type", {
        "type": dict,
        "required": True,
        "fields": OrderedDict([
            ("type_name", {
                "type": str,
                "required": True,
                "legal_values": [
                    "地质奇观", "水域风光", "天象季相景观",
                    "生态景观", "名山胜岳"
                ]
            }),
            ("sub_type", {
                "type": str,
                "required": True,
                "description": "具体子类型，如: 溶洞景区/湖泊景区/草原景区等"
            }),
        ])
    }),
    ("landscape_style", {
        "type": list,
        "required": True,
        "min_items": 2,
        "item_schema": OrderedDict([
            ("style_name", {
                "type": str,
                "required": True,
                "legal_values": ["地貌成因", "景观气质", "地域自然带"]
            }),
            ("sub_style", {
                "type": str,
                "required": True,
                "description": "用2-6字中文短词描述"
            }),
        ])
    }),
    ("visual_features", {
        "type": list,
        "required": True,
        "min_items": 5,
        "item_schema": OrderedDict([
            ("visual_elements", {
                "type": str,
                "required": True,
                "legal_values": [
                    "地貌形态", "地表基质", "植被类型", "主色调",
                    "空间层次", "水体形态", "天空状态"
                ]
            }),
            ("specific_feature", {
                "type": str,
                "required": True,
                "description": "用2-6字中文短词描述"
            }),
        ])
    }),
])

# 类型映射
SCHEMA_MAP = {
    "architectural_spot": ("architectural_spot", ARCHITECTURAL_SPOT_SCHEMA),
    "artifacts": ("artifacts", ARTIFACTS_SCHEMA),
    "landscape": ("landscape", LANDSCAPE_SCHEMA),
}

# min_items 检查中，低于此值的条目被认为是内容不足
MIN_VISUAL_FEATURES = {
    "architectural_spot": 5,
    "artifacts": 5,
    "landscape": 5,
}

MIN_LANDSCAPE_STYLE = 2

# 合法 entity type 列表
VALID_ENTITY_TYPES = ["architectural_spot", "artifacts", "landscape"]
