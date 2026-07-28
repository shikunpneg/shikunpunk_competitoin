"""修复 target_attrs 格式：嵌套结构 → 官方扁平结构"""
import json
import copy

INPUT = 'submit_bert_vl.jsonl'
OUTPUT = 'submit_bert_vl_fixed.jsonl'

def fix_target_attrs(ta):
    """转换 target_attrs 从嵌套格式到官方扁平格式"""
    result = {}
    visual = ta.get('visual_features', [])
    result['visual_features'] = visual
    
    # 如果 type_name 已经在顶层，无需修复
    if 'type_name' in ta:
        return ta
    
    # 检测 artifacts 类型
    if 'artifacts_type' in ta and isinstance(ta['artifacts_type'], dict):
        nested = ta['artifacts_type']
        result['type_name'] = nested.get('type_name', 'artifacts')
        result['artifacts_type'] = nested.get('sub_type', '')
    
    # 检测 architectural_spot 类型
    elif 'architectural_type' in ta and isinstance(ta['architectural_type'], dict):
        nested = ta['architectural_type']
        result['type_name'] = nested.get('type_name', 'architectural_spot')
        result['architectural_type'] = nested.get('sub_type', '')
        # architectural_style 可能是数组
        if 'architectural_style' in ta:
            style = ta['architectural_style']
            if isinstance(style, dict) and 'style_name' in style:
                result['architectural_style'] = style['style_name']
            elif isinstance(style, list) and len(style) > 0:
                if isinstance(style[0], dict) and 'style_name' in style[0]:
                    result['architectural_style'] = style[0]['style_name']
                else:
                    result['architectural_style'] = str(style[0])
            else:
                result['architectural_style'] = str(style) if style else ''
    
    # 检测 landscape 类型
    elif 'landscape_type' in ta and isinstance(ta['landscape_type'], dict):
        nested = ta['landscape_type']
        result['type_name'] = nested.get('type_name', 'landscape')
        result['landscape_type'] = nested.get('sub_type', '')
        if 'landscape_style' in ta:
            style = ta['landscape_style']
            if isinstance(style, dict) and 'style_name' in style:
                result['landscape_style'] = style['style_name']
            elif isinstance(style, list) and len(style) > 0:
                if isinstance(style[0], dict) and 'style_name' in style[0]:
                    result['landscape_style'] = style[0]['style_name']
                else:
                    result['landscape_style'] = str(style[0])
            else:
                result['landscape_style'] = str(style) if style else ''
    
    else:
        # 无法识别的格式，原样返回
        return ta
    
    return result


# 读取并修复
with open(INPUT, 'r', encoding='utf-8') as f:
    lines = [json.loads(l) for l in f]

fixed_count = 0
for l in lines:
    if not l['id'].startswith('p_'):
        old_ta = l.get('target_attrs', {})
        new_ta = fix_target_attrs(old_ta)
        if new_ta != old_ta:
            l['target_attrs'] = new_ta
            fixed_count += 1

# 输出修复后的文件
with open(OUTPUT, 'w', encoding='utf-8') as f:
    for l in lines:
        f.write(json.dumps(l, ensure_ascii=False) + '\n')

print(f'修复完成: {fixed_count}/202 条图片 target_attrs 已转换')
print(f'输出文件: {OUTPUT}')

# 验证修复效果
with open(OUTPUT, 'r', encoding='utf-8') as f:
    new_lines = [json.loads(l) for l in f]

imgs = [l for l in new_lines if not l['id'].startswith('p_')]
correct_type = sum(1 for l in imgs if 'type_name' in l.get('target_attrs', {}))
print(f'修复后 type_name 在顶层的图片: {correct_type}/202')

# 展示前3条
print()
for l in imgs[:3]:
    print(f'{l["id"]}: {json.dumps(l["target_attrs"], ensure_ascii=False)[:300]}')
