"""挖掘训练集中的泛化实体（负面实体表）"""
import json
from collections import Counter
import re

with open('dataset/train.jsonl', encoding='utf-8') as f:
    lines = f.readlines()

all_entities = []
for line in lines:
    d = json.loads(line)
    for e in d.get('entities', []):
        all_entities.append(e)

print(f"总实体数: {len(all_entities)}")
print()

# ======== 1. 单字/双字实体分析 ========
short_entities = [e for e in all_entities if len(e) <= 2]
short_counter = Counter(short_entities)
print("=== 单/双字实体 Top 60 ===")
for e, cnt in short_counter.most_common(60):
    print(f"  「{e}」: {cnt}次")
print()

# ======== 2. 高频实体分析 ========
entity_counter = Counter(all_entities)
print("=== 高频实体 Top 80 ===")
for e, cnt in entity_counter.most_common(80):
    print(f"  「{e}」: {cnt}次")
print()

# ======== 3. 人工匹配泛化词模式 ========
# 常见的泛化/通用词模式
generic_patterns = [
    '地方', '地区', '区域', '地带', '场所', '场地', '地点',
    '特色', '特点', '特征', '特性', '风格', '样式', '形式', '方式',
    '游客', '游人', '观众', '客人', '访客', '旅游', '观光',
    '大门', '入口', '出口', '门口', '广场', '中心',
    '风景', '风光', '景色', '景观', '景致', '景象',
    '历史', '文化', '传统', '民俗', '风俗', '习惯',
    '建筑', '结构', '设施', '设备', '工具', '物品',
    '著名', '知名', '重要', '主要', '核心', '基本',
    '部分', '方面', '领域', '范围', '类型', '种类',
    '年代', '时期', '时代', '时间', '期间', '阶段',
    '活动', '运动', '项目', '工程', '计划', '方案',
    '作品', '著作', '文章', '内容', '题材', '主题',
    '文物', '遗产', '古迹', '遗址', '原址',
    '其中', '之间', '之中', '之一', '等地',
    '第一', '第二', '第三', '最后', '最初',
    '当时', '目前', '现在', '过去', '未来',
    '全国', '中国', '世界', '国际', '国内',
    '著名', '最大', '最小', '最早', '唯一',
    '保护', '发展', '建设', '开发', '管理',
]

generic_found = []
total = 0
for e, cnt in entity_counter.most_common(500):
    for pat in generic_patterns:
        if pat == e or (len(e) <= 4 and pat in e):
            generic_found.append((e, cnt))
            total += cnt
            break

print(f"=== 匹配到泛化词模式（{len(generic_found)}个）===")
for e, cnt in generic_found:
    print(f"  「{e}」: {cnt}次")
print(f"  总计泛化实体出现次数: {total}")
print()

# ======== 4. 看起来像泛化词但未匹配到的 ========
# 按语义判断：非专有名词、非人名、非地名、非具体概念的2-4字实体
manual_generic = []
for e in all_entities:
    e_stripped = e.strip()
    if len(e_stripped) <= 6 and e_stripped.isalpha() and e_stripped.isascii() == False:
        # Check if it starts with a Chinese character that suggests generic
        import unicodedata
        # 如果是纯中文且不像专名
        if any(kw in e for kw in ['一', '二', '三', '四', '五', '六', '七', '八', '九', '十', '此', '其', '每', '各', '某', '该']):
            manual_generic.append(e)

manual_counter = Counter(manual_generic)
print("=== 含序数/指代词的实体 Top 30 ===")
for e, cnt in manual_counter.most_common(30):
    print(f"  「{e}」: {cnt}次")
print()

# ======== 5. 所有出现次数>=3的实体中识别"可疑泛化词" ========
# 规则: 2-4字、不是明显地名结尾(省/市/县/村/园/山/湖)、不是人名(帝/王/皇)、不是朝代(朝/代/时期)、不是量词(年/月/日/个)
# 且出现在>=2个不同段落中
suspicious = []
for e, cnt in entity_counter.most_common():
    if cnt < 3 or len(e) < 2 or len(e) > 6:
        continue
    # 排除明显的地名结尾
    if any(e.endswith(suf) for suf in ['省','市','县','区','镇','村','园','山','湖','江','河','海','岛','桥','塔','楼','寺','庙','馆','宫','殿','陵']):
        continue
    # 排除人名模式
    if any(e.endswith(suf) for suf in ['帝','王','皇','后','军','氏','公','侯']):
        continue
    # 排除朝代/时间
    if any(e.endswith(suf) for suf in ['朝','代','时期','年间','世纪','年']):
        continue
    # 排除数字开头的年份
    if e[0].isdigit():
        continue
    # 剩下的可疑
    suspicious.append((e, cnt))

print(f"=== 可疑泛化词 Top 50（排除地名/人名/朝代后）===")
for e, cnt in suspicious[:50]:
    print(f"  「{e}」: {cnt}次")
