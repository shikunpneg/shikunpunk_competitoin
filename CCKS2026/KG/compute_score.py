"""
CCKS 2026 评测得分计算函数
根据官方评价标准实现：
  综合得分 = F1_task1 × 0.6 + F1_task2 × 0.4
  F1_task1 = 实体提取F1 × 0.6 + 关系提取F1 × 0.4

用法:
  python compute_score.py --pred submit.jsonl --truth dataset/train.jsonl
  python compute_score.py --pred submit.jsonl --truth dataset/train.jsonl --verbose
"""
import json
import re
import argparse
from collections import Counter


# ============ 归一化工具 ============

def normalize(text):
    """归一化：去除首尾空格、统一全半角"""
    if not isinstance(text, str):
        text = str(text)
    text = text.strip()
    # 全角转半角
    result = []
    for ch in text:
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:
            result.append(chr(code - 0xFEE0))
        elif code == 0x3000:
            result.append(chr(0x0020))
        else:
            result.append(ch)
    return ''.join(result)


# ============ 子任务一：实体提取 F1 ============

def compute_entity_f1(pred_entities_list, gold_entities_list):
    """
    实体提取 Micro-F1
    pred_entities_list: list of list[str]，每个passage的预测实体列表
    gold_entities_list: list of list[str]，每个passage的标准实体列表
    """
    tp = fp = fn = 0
    for preds, golds in zip(pred_entities_list, gold_entities_list):
        pred_set = set(normalize(e) for e in preds)
        gold_set = set(normalize(e) for e in golds)
        tp += len(pred_set & gold_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1, tp, fp, fn


# ============ 子任务一：关系提取 F1 ============

def normalize_triple(triple):
    """归一化三元组的三个字段"""
    return (
        normalize(triple.get('subject', '')),
        normalize(triple.get('description', '')),
        normalize(triple.get('object', '')),
    )

def compute_relation_f1(pred_relations_list, gold_relations_list):
    """
    关系提取 Micro-F1（三元组级精确匹配）
    pred_relations_list: list of list[dict]，每个passage的预测关系列表
    gold_relations_list: list of list[dict]，每个passage的标准关系列表
    """
    tp = fp = fn = 0
    for preds, golds in zip(pred_relations_list, gold_relations_list):
        pred_set = set(normalize_triple(r) for r in preds)
        gold_set = set(normalize_triple(r) for r in golds)
        tp += len(pred_set & gold_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1, tp, fp, fn


# ============ 子任务一综合 ============

def compute_task1_score(pred_entities, gold_entities, pred_relations, gold_relations):
    """子任务一得分 = 实体F1 × 0.6 + 关系F1 × 0.4"""
    ent_p, ent_r, ent_f1, _, _, _ = compute_entity_f1(pred_entities, gold_entities)
    rel_p, rel_r, rel_f1, _, _, _ = compute_relation_f1(pred_relations, gold_relations)
    task1_f1 = ent_f1 * 0.6 + rel_f1 * 0.4
    return {
        'entity_f1': ent_f1,
        'entity_precision': ent_p,
        'entity_recall': ent_r,
        'relation_f1': rel_f1,
        'relation_precision': rel_p,
        'relation_recall': rel_r,
        'task1_f1': task1_f1,
    }


# ============ 子任务二：属性抽取 F1 ============

def extract_type_name(gold_ta):
    """从 gold target_attrs 中提取 type_name（可能嵌套在 type 字段内）"""
    if 'type_name' in gold_ta:
        return gold_ta['type_name']
    for key in ['architectural_type', 'artifacts_type', 'landscape_type']:
        if key in gold_ta and isinstance(gold_ta[key], dict) and 'type_name' in gold_ta[key]:
            return gold_ta[key]['type_name']
    return ''

def get_attr_fields(type_name):
    """根据 type_name 返回需要评估的属性字段列表"""
    schema = {
        'architectural_spot': ['architectural_type', 'architectural_style', 'visual_features'],
        'artifacts': ['artifacts_type', 'visual_features'],
        'landscape': ['landscape_type', 'landscape_style', 'visual_features'],
    }
    return schema.get(type_name, [])

def flatten_attr_values(value):
    """将属性值展开为字符串集合"""
    if isinstance(value, str):
        return {normalize(value)}
    elif isinstance(value, list):
        items = set()
        for item in value:
            if isinstance(item, dict):
                # visual_features: [{"visual_elements": "...", "specific_feature": "..."}]
                items.add(normalize(json.dumps(item, ensure_ascii=False)))
            else:
                items.add(normalize(str(item)))
        return items
    elif isinstance(value, dict):
        return {normalize(json.dumps(value, ensure_ascii=False))}
    else:
        return {normalize(str(value))}

def compute_attribute_f1(pred_list, gold_list):
    """
    属性抽取 Micro-F1（跨模态知识扩充）
    pred_list: list of dict，每个图片条目的预测 target_attrs
    gold_list: list of dict，每个图片条目的标准 target_attrs
    
    对每个属性字段分别计算后平均
    """
    field_tp = Counter()
    field_fp = Counter()
    field_fn = Counter()
    field_count = Counter()
    
    total_tp = total_fp = total_fn = 0
    
    for pred_ta, gold_ta in zip(pred_list, gold_list):
        type_name = extract_type_name(gold_ta)
        fields = get_attr_fields(type_name)
        
        for field in fields:
            pred_val = pred_ta.get(field)
            gold_val = gold_ta.get(field)
            
            pred_set = flatten_attr_values(pred_val) if pred_val else set()
            gold_set = flatten_attr_values(gold_val) if gold_val else set()
            
            tp = len(pred_set & gold_set)
            fp = len(pred_set - gold_set)
            fn = len(gold_set - pred_set)
            
            field_tp[field] += tp
            field_fp[field] += fp
            field_fn[field] += fn
            total_tp += tp
            total_fp += fp
            total_fn += fn
            field_count[field] += 1
    
    # 每个字段的F1
    field_results = {}
    for field in field_tp:
        tp, fp, fn = field_tp[field], field_fp[field], field_fn[field]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        field_results[field] = {'precision': p, 'recall': r, 'f1': f1}
    
    # 总体Micro-F1
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'attribute_f1': f1,
        'attribute_precision': precision,
        'attribute_recall': recall,
        'field_details': field_results,
        'total_tp': total_tp,
        'total_fp': total_fp,
        'total_fn': total_fn,
    }


# ============ 综合得分 ============

def compute_total_score(task1_f1, task2_f1):
    """综合得分 = F1_task1 × 0.6 + F1_task2 × 0.4"""
    return task1_f1 * 0.6 + task2_f1 * 0.4


# ============ 主入口 ============

def load_jsonl(path):
    """加载 JSONL 文件"""
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def align_by_id(pred_data, gold_data):
    """按 ID 对齐预测和标准答案，只取 passage 或只取 image"""
    gold_map = {d['id']: d for d in gold_data}
    
    # Passage 条目（有 passage 字段的）
    gold_passage = {k: v for k, v in gold_map.items() if 'passage' in v}
    pred_passage = [d for d in pred_data if d['id'] in gold_passage]
    pred_passage.sort(key=lambda x: list(gold_passage.keys()).index(x['id']))
    
    # 图片条目（无 passage 字段，有 target_attrs）
    gold_images = {k: v for k, v in gold_map.items() if 'passage' not in v and 'target_attrs' in v}
    pred_images = [d for d in pred_data if d['id'] in gold_images]
    pred_images.sort(key=lambda x: list(gold_images.keys()).index(x['id']))
    
    # 按 gold 顺序对齐
    aligned_passage = []
    for gid in gold_passage:
        for p in pred_passage:
            if p['id'] == gid:
                aligned_passage.append((p, gold_passage[gid]))
                break
    
    aligned_images = []
    for gid in gold_images:
        for p in pred_images:
            if p['id'] == gid:
                aligned_images.append((p, gold_images[gid]))
                break
    
    return aligned_passage, aligned_images


def compute_score(pred_path, gold_path, verbose=False):
    """计算完整评测得分"""
    pred_data = load_jsonl(pred_path)
    gold_data = load_jsonl(gold_path)
    
    aligned_passage, aligned_images = align_by_id(pred_data, gold_data)
    
    if not aligned_passage:
        print("[ERROR] 没有对齐的 passage 条目")
        return
    if not aligned_images:
        print("[WARN] 没有对齐的图片条目，子任务二跳过")
    
    print(f"对齐: {len(aligned_passage)} passage, {len(aligned_images)} 图片")
    print()
    
    # ====== 子任务一 ======
    pred_entities = [p.get('entities', []) for p, _ in aligned_passage]
    gold_entities = [g.get('entities', []) for _, g in aligned_passage]
    pred_relations = [p.get('relations', []) for p, _ in aligned_passage]
    gold_relations = [g.get('relations', []) for _, g in aligned_passage]
    
    task1 = compute_task1_score(pred_entities, gold_entities, pred_relations, gold_relations)
    
    print("=" * 50)
    print("子任务一: 实体抽取 + 关系抽取")
    print("=" * 50)
    print(f"  实体提取: P={task1['entity_precision']:.4f}, R={task1['entity_recall']:.4f}, F1={task1['entity_f1']:.4f}")
    print(f"  关系提取: P={task1['relation_precision']:.4f}, R={task1['relation_recall']:.4f}, F1={task1['relation_f1']:.4f}")
    print(f"  子任务一得分 = {task1['entity_f1']:.4f}×0.6 + {task1['relation_f1']:.4f}×0.4 = {task1['task1_f1']:.4f}")
    
    # ====== 子任务二 ======
    task2 = None
    if aligned_images:
        pred_attrs = [p.get('target_attrs', {}) for p, _ in aligned_images]
        gold_attrs = [g.get('target_attrs', {}) for _, g in aligned_images]
        
        task2 = compute_attribute_f1(pred_attrs, gold_attrs)
        
        print()
        print("=" * 50)
        print("子任务二: 跨模态知识扩充 (属性抽取)")
        print("=" * 50)
        print(f"  属性抽取: P={task2['attribute_precision']:.4f}, R={task2['attribute_recall']:.4f}, F1={task2['attribute_f1']:.4f}")
        if verbose and task2['field_details']:
            print("  各字段详情:")
            for field, details in task2['field_details'].items():
                print(f"    {field}: P={details['precision']:.4f}, R={details['recall']:.4f}, F1={details['f1']:.4f}")
    
    # ====== 综合得分 ======
    task2_f1 = task2['attribute_f1'] if task2 else 0.0
    total = compute_total_score(task1['task1_f1'], task2_f1)
    
    print()
    print("=" * 50)
    print("综合排名")
    print("=" * 50)
    print(f"  综合得分 = {task1['task1_f1']:.4f}×0.6 + {task2_f1:.4f}×0.4 = {total:.4f}")
    print()
    
    return {
        'task1': task1,
        'task2': task2,
        'total_score': total,
    }


def main():
    parser = argparse.ArgumentParser(description='CCKS 2026 评测得分计算')
    parser.add_argument('--pred', required=True, help='预测文件 (JSONL)')
    parser.add_argument('--truth', required=True, help='标准答案文件 (JSONL)')
    parser.add_argument('--verbose', action='store_true', help='输出详细信息')
    args = parser.parse_args()
    
    compute_score(args.pred, args.truth, verbose=args.verbose)


if __name__ == '__main__':
    main()
