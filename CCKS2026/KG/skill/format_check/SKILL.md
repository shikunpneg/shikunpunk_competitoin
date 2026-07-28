# CCKS 提交文件格式审查 SKILL

## 目标
检查提交给 CCKS 评测系统的 JSONL / CSV 文件是否符合官方格式规范，提前发现格式错误避免提交失败。

## 检查项

| # | 检查项 | 说明 | 严重程度 |
|---|--------|------|---------|
| 1 | **文件完整性** | 文件存在、非空、行数正确（402条） | ❌ 阻塞 |
| 2 | **JSON 解析** | 每行都能解析为合法 JSON | ❌ 阻塞 |
| 3 | **ID 对齐** | 所有 id 与 test_b.jsonl 一致，顺序相同 | ❌ 阻塞 |
| 4 | **字段完备性** | 每行含 id / entities / relations / target_attrs | ⚠️ 警告 |
| 5 | **实体格式** | entities 是字符串列表 | ⚠️ 警告 |
| 6 | **关系格式** | 每条 relation 含 subject/description/object | ⚠️ 警告 |
| 7 | **关系-实体一致性** | subject/object 均在 entities 中 | ⚠️ 警告 |
| 8 | **target_attrs 结构** | 按 type 字段校验 JSON 结构合法性 | ⚠️ 警告 |
| 9 | **去重检查** | relations 和 visual_features 去重 | ⚠️ 警告 |
| 10 | **CSV 格式** | 列正确、JSON 字符串转义正确 | ❌ 阻塞 |

## 使用方法

```bash
# 检查 JSONL 文件
python skill/format_check/format_check.py --file submit_bert_vl.jsonl

# 检查 CSV 文件
python skill/format_check/format_check.py --file submit_bert_vl.csv

# 同时检查两个
python skill/format_check/format_check.py --file submit_bert_vl.jsonl --csv submit_bert_vl.csv

# 指定参考测试集（用于 ID 对齐校验）
python skill/format_check/format_check.py --file submit.jsonl --ref dataset/test.jsonl

# 只看统计摘要（不报错）
python skill/format_check/format_check.py --file submit.jsonl --summary-only
```

## 输出示例

```
[OK] 文件存在: submit_bert_vl.jsonl (621KB)
[OK] JSON 解析: 402/402 行通过
[OK] ID 对齐: 402/402 与测试集一致
[WARN] 关系-实体一致性: p_169 中 "苏轼" 不在 entities 列表
[WARN] target_attrs: t3_052 缺少 landscape_style
[STATS] passage: 200, 图片: 202, 总关系: 4135, 有attr图片: 202/202
```

## 文件清单

```
skill/format_check/
├── SKILL.md              # 本文件
├── format_check.py       # 主检查脚本
└── target_schema.py      # target_attrs 字段结构定义
