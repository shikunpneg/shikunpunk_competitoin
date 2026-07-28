"""分析训练集实体模式的模板 - 做远程监督式参照表"""
import json
from collections import Counter
import re

with open('dataset/train.jsonl', encoding='utf-8') as f:
    lines = f.readlines()

all_entities = []
all_relations = []

for line in lines:
    d = json.loads(line)
    for e in d.get('entities', []):
        all_entities.append(e)
    for r in d.get('relations', []):
        all_relations.append(r)

print(f"总样本: {len(lines)}")
print(f"总实体数: {len(all_entities)}")
print(f"总关系数: {len(all_relations)}")
print()

# ======== 1. 实体后缀/结尾词分析 ========
suffix_count = Counter()
for e in all_entities:
    # 取最后1-3个字作为后缀
    for length in [1, 2]:
        if len(e) >= length:
            suffix_count[e[-length:]] += 1

print("=== 实体结尾词 Top 30 ===")
for suffix, cnt in suffix_count.most_common(30):
    print(f"  「{suffix}」: {cnt}次")
print()

# ======== 2. 实体首字/开始词分析 ========
prefix_count = Counter()
for e in all_entities:
    for length in [1, 2]:
        if len(e) >= length:
            prefix_count[e[:length]] += 1

print("=== 实体开头词 Top 30 ===")
for prefix, cnt in prefix_count.most_common(30):
    print(f"  「{prefix}」: {cnt}次")
print()

# ======== 3. 实体长度分布 ========
lengths = [len(e) for e in all_entities]
print(f"=== 实体长度分布 ===")
print(f"  最短: {min(lengths)}字, 最长: {max(lengths)}字, 平均: {sum(lengths)/len(lengths):.1f}字")
# 分组
for l in range(1, 11):
    cnt = sum(1 for x in lengths if x == l)
    if cnt > 0:
        print(f"  {l}字: {cnt}个 ({cnt/len(lengths)*100:.1f}%)")
print()

# ======== 4. 实体模式聚类（看是什么类型的实体）=======
# 用关键词推断实体类型
type_patterns = {
    "景点/地点名": ['村', '园', '山', '湖', '江', '河', '海', '岛', '塔', '桥', '楼', '寺', '庙', '祠', '馆', '宫', '殿', '陵', '墓', '亭', '阁', '台', '洞', '泉', '瀑', '峰', '谷', '岩', '洞', '峡', '滩', '湾', '寨', '堡', '关', '驿', '渡', '港', '矶', '洲', '渚'],
    "行政区划": ['省', '市', '县', '区', '镇', '乡', '村', '州', '郡', '府', '道', '路', '街', '巷', '里', '弄', '号'],
    "文物/器物": ['镜', '瓶', '瓷', '玉', '鼎', '碑', '帖', '画', '像', '俑', '器', '钱', '币', '印', '章', '剑', '刀', '枪', '甲', '冠', '带', '佩', '饰', '雕', '塑', '漆', '陶', '瓦', '砖'],
    "建筑": ['楼', '阁', '亭', '台', '殿', '堂', '厅', '房', '屋', '宅', '院', '府', '邸', '祠', '庙', '寺', '观', '庵', '宫', '塔', '堡', '墙', '门', '窗', '梁', '柱', '桥', '堤', '坝', '廊', '轩', '榭', '舫', '斋', '室'],
    "人物": ['帝', '王', '皇', '后', '妃', '将', '军', '士', '大夫', '生', '子', '公', '侯', '伯', '卿', '臣', '民', '翁', '父', '母', '兄', '弟', '姐', '妹', '氏', '某', '某氏'],
    "时代/朝代": ['朝', '代', '时期', '年代', '年间', '世纪', '年'],
    "文化概念": ['文化', '艺术', '文学', '音乐', '舞蹈', '戏剧', '节日', '风俗', '习惯', '传统', '非遗', '遗产', '信仰', '宗教', '思想', '学说', '制度', '礼仪', '工艺', '技术', '运动', '革命', '战争'],
    "组织机构": ['党', '军', '团', '队', '部', '委', '会', '局', '处', '科', '组', '所', '院', '校', '社', '厂', '矿', '公司', '集团', '组织', '协会', '联盟', '基金会'],
    "事件": ['事变', '战争', '起义', '革命', '运动', '事件', '会议', '谈判', '条约', '宣言', '战役', '冲突'],
    "文献/作品": ['记', '传', '书', '经', '典', '录', '集', '篇', '章', '卷', '册', '文', '赋', '诗', '词', '曲', '歌', '谣', '谱', '图', '画', '法', '论', '说', '考', '注', '疏', '正义'],
}

type_counts = Counter()
unclassified = []
for e in all_entities:
    classified = False
    for tname, patterns in type_patterns.items():
        for p in patterns:
            if p in e and len(e) <= 15:  # 太长的不算
                type_counts[tname] += 1
                classified = True
                break
        if classified:
            break
    if not classified:
        unclassified.append(e)

print("=== 按关键词推断的实体类型分布 ===")
for tname, cnt in type_counts.most_common():
    print(f"  {tname}: {cnt}个 ({cnt/len(all_entities)*100:.1f}%)")
print(f"  未分类: {len(unclassified)}个 ({len(unclassified)/len(all_entities)*100:.1f}%)")
print()

# 展示未分类的实体
unclassified_examples = [e for e in unclassified if len(e) >= 3][:40]
print(f"=== 未分类实体示例（前40） ===")
print(unclassified_examples)
