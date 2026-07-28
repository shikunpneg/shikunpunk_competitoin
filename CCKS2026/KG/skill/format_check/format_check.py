"""CCKS 提交文件格式审查工具

检查 JSONL / CSV 提交文件是否符合官方格式规范。
在提交前运行，避免因格式错误被评测系统拒绝。

用法:
  python format_check.py --file submit.jsonl
  python format_check.py --file submit.jsonl --ref test_b.jsonl
  python format_check.py --file submit.jsonl --csv submit.csv
  python format_check.py --file submit.jsonl --summary-only
"""
import os, sys, json, csv, argparse
from collections import Counter
from target_schema import SCHEMA_MAP, VALID_ENTITY_TYPES


# ========== 颜色输出 ==========
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
BOLD = "\033[1m"
END = "\033[0m"

OK = f"{GREEN}[OK]{END}"
WARN = f"{YELLOW}[WARN]{END}"
ERR = f"{RED}[ERR]{END}"
HEAD = f"{CYAN}{BOLD}"


def ok(msg): print(f"  {OK} {msg}")
def warn(msg): print(f"  {WARN} {msg}")
def err(msg): print(f"  {ERR} {msg}")


# ========== 核心检查 ==========

def load_test_ids(ref_path):
    """加载测试集 ID 列表（用于对齐校验）"""
    ids = []
    if not os.path.exists(ref_path):
        warn(f"测试集文件不存在: {ref_path}，跳过 ID 对齐检查")
        return None
    with open(ref_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                ids.append(d["id"])
    return ids


def check_jsonl(filepath, ref_ids=None, summary_only=False):
    """检查 JSONL 格式提交文件"""
    print(f"\n{HEAD}===== JSONL 格式检查: {filepath} ====={END}")

    # 1. 文件存在 / 大小
    if not os.path.exists(filepath):
        err(f"文件不存在: {filepath}")
        return
    fsize = os.path.getsize(filepath)
    ok(f"文件存在 ({fsize // 1024}KB)")

    # 2. 读取所有行
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    if not lines:
        err("文件为空")
        return
    ok(f"共 {len(lines)} 行")

    # 3. 逐行解析
    records = []
    parse_errors = []
    for i, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            parse_errors.append((i, "空行"))
            continue
        try:
            d = json.loads(line)
            records.append(d)
        except json.JSONDecodeError as e:
            parse_errors.append((i, str(e)))
            records.append(None)

    good = len(records) - len(parse_errors)
    if parse_errors:
        err(f"JSON 解析: {good}/{len(lines)} 行通过, {len(parse_errors)} 行失败")
        for idx, msg in parse_errors[:5]:
            err(f"  第 {idx} 行: {msg}")
    else:
        ok(f"JSON 解析: {good}/{len(lines)} 行通过")
    records = [r for r in records if r is not None]
    if not records:
        err("没有有效记录")
        return

    # 4. ID 对齐
    if ref_ids:
        submit_ids = [r["id"] for r in records]
        if submit_ids == ref_ids:
            ok(f"ID 对齐: {len(submit_ids)}/{len(ref_ids)} 与测试集一致（顺序一致）")
        else:
            set_submit = set(submit_ids)
            set_ref = set(ref_ids)
            missing = set_ref - set_submit
            extra = set_submit - set_ref
            if missing:
                err(f"缺少 ID: {sorted(missing)[:10]}...")
            if extra:
                err(f"多余 ID: {sorted(extra)[:10]}...")
            # 检查顺序
            order_mismatch = sum(1 for a, b in zip(submit_ids, ref_ids) if a != b)
            if order_mismatch:
                warn(f"顺序不一致: {order_mismatch} 条顺序与测试集不同")
    else:
        ok(f"共 {len(records)} 条记录（未做 ID 对齐）")

    # 5. 字段完备性
    required_fields = {"id", "entities", "relations", "target_attrs"}
    field_issues = 0
    for r in records:
        missing = required_fields - set(r.keys())
        if missing:
            field_issues += 1
            if field_issues <= 3:
                warn(f"{r.get('id', '?')} 缺少字段: {missing}")
    if field_issues:
        warn(f"字段不完整: {field_issues}/{len(records)} 条缺少字段")
    else:
        ok(f"字段完备: 所有记录均含 id/entities/relations/target_attrs")

    if summary_only:
        _print_summary(records)
        return

    # 6. 实体格式
    entity_issues = 0
    for r in records:
        ents = r.get("entities", [])
        if not isinstance(ents, list):
            entity_issues += 1
            if entity_issues <= 3:
                err(f"{r['id']} entities 不是列表")
            continue
        for e in ents:
            if not isinstance(e, str):
                entity_issues += 1
                if entity_issues <= 3:
                    warn(f"{r['id']} entities 中含非字符串: {e}")
    if entity_issues:
        warn(f"{entity_issues} 条记录实体格式有问题")
    else:
        ok("实体格式: 全部为字符串列表")

    # 7. 关系格式检查
    rel_issues = 0
    rel_empty_passage = 0
    for r in records:
        rels = r.get("relations", [])
        if not rels and r.get("id", "").startswith("p_"):
            rel_empty_passage += 1
        for rel in rels:
            if not isinstance(rel, dict):
                rel_issues += 1
                continue
            for field in ["subject", "description", "object"]:
                if field not in rel:
                    rel_issues += 1
                    if rel_issues <= 5:
                        warn(f"{r['id']} relation 缺少 {field}: {json.dumps(rel, ensure_ascii=False)[:100]}")
    if rel_issues:
        warn(f"{rel_issues} 条关系格式有问题")
    else:
        ok("关系格式: 全部含 subject/description/object")

    # 8. 关系-实体一致性
    rel_ent_issues = []
    for r in records:
        if not r.get("id", "").startswith("p_"):
            continue
        ents = set(r.get("entities", []))
        for rel in r.get("relations", []):
            s = rel.get("subject", "")
            o = rel.get("object", "")
            if s and s not in ents:
                rel_ent_issues.append((r["id"], s))
                break
            if o and o not in ents:
                rel_ent_issues.append((r["id"], o))
                break
    if rel_ent_issues:
        warn(f"关系-实体一致性: {len(rel_ent_issues)} 条中 subject/object 不在 entities 中")
        for pid, ent in rel_ent_issues[:5]:
            warn(f"  {pid}: \"{ent}\" 不在 entities 列表")
    else:
        ok("关系-实体一致性: 所有 subject/object 均在 entities 中")

    # 9. target_attrs 结构
    attr_issues = 0
    attr_counts = Counter()
    for r in records:
        ta = r.get("target_attrs", {})
        if not ta:
            continue
        entity_type = r.get("type", "")
        # 从 test_b 看 type，没提供则根据 key 推测
        detected_type = None
        for t, (name, schema) in SCHEMA_MAP.items():
            if any(k.startswith(name.split("_")[0]) for k in ta.keys()):
                detected_type = t
                break
            # 检查顶层 key 是否匹配
            schema_keys = {k for k, v in schema.items()}
            ta_keys = set(ta.keys())
            if schema_keys and schema_keys.issubset(ta_keys):
                detected_type = t
                break
        if detected_type:
            attr_counts[detected_type] += 1
        # 检查空值
        if not ta:
            attr_issues += 1

    if attr_issues:
        warn(f"{attr_issues} 条 target_attrs 为空")
    ok(f"target_attrs: {dict(attr_counts)}")

    # 10. 去重
    dup_rels = 0
    for r in records:
        rels = r.get("relations", [])
        seen = set()
        for rel in rels:
            key = (rel.get("subject", ""), rel.get("description", ""), rel.get("object", ""))
            if key in seen:
                dup_rels += 1
                break
            seen.add(key)
    if dup_rels:
        warn(f"去重: {dup_rels} 条包含重复关系")
    else:
        ok("去重: 无重复关系")

    # 11. 统计摘要
    _print_summary(records)

    # 总结
    total_issues = (len(parse_errors) + field_issues + entity_issues +
                    rel_issues + len(rel_ent_issues) + attr_issues + dup_rels)
    if total_issues == 0:
        print(f"\n  {GREEN}> 全部检查通过！可以提交！{END}")
    else:
        print(f"\n  {YELLOW}> 共发现 {total_issues} 个问题，建议修复后提交{END}")


def check_csv(filepath, ref_ids=None):
    """检查 CSV 格式提交文件"""
    print(f"\n{HEAD}===== CSV 格式检查: {filepath} ====={END}")

    if not os.path.exists(filepath):
        err(f"文件不存在: {filepath}")
        return
    fsize = os.path.getsize(filepath)
    ok(f"文件存在 ({fsize // 1024}KB)")

    with open(filepath, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if len(rows) < 2:
        err("CSV 文件至少需要表头+1行数据")
        return

    header = rows[0]
    required_cols = ["id", "entities", "relations", "target_attrs"]
    for col in required_cols:
        if col not in header:
            err(f"缺少必要列: {col}")

    col_id = header.index("id")
    col_ents = header.index("entities") if "entities" in header else -1
    col_rels = header.index("relations") if "relations" in header else -1
    col_attrs = header.index("target_attrs") if "target_attrs" in header else -1

    ok(f"列: {header}")
    ok(f"数据行: {len(rows) - 1} 行")

    # 检查 JSON 字符串格式
    json_errors = 0
    for i, row in enumerate(rows[1:], 2):
        if col_ents >= 0 and row[col_ents].strip():
            try:
                json.loads(row[col_ents])
            except json.JSONDecodeError:
                json_errors += 1
                if json_errors <= 3:
                    err(f"第 {i} 行 entities JSON 格式错误")
        if col_rels >= 0 and row[col_rels].strip():
            try:
                json.loads(row[col_rels])
            except json.JSONDecodeError:
                json_errors += 1
        if col_attrs >= 0 and row[col_attrs].strip():
            try:
                json.loads(row[col_attrs])
            except json.JSONDecodeError:
                json_errors += 1

    if json_errors:
        err(f"JSON 字符串解析错误: {json_errors} 处")
    else:
        ok("JSON 字符串格式: 全部合法")

    # ID 对齐
    if ref_ids and col_id >= 0:
        csv_ids = [row[col_id] for row in rows[1:]]
        if csv_ids == ref_ids:
            ok(f"ID 对齐: {len(csv_ids)} 条与测试集一致")
        else:
            missing = set(ref_ids) - set(csv_ids)
            extra = set(csv_ids) - set(ref_ids)
            if missing: err(f"缺少 ID: {sorted(missing)[:10]}")
            if extra: err(f"多余 ID: {sorted(extra)[:10]}")

    print(f"\n  {GREEN}✅ CSV 格式检查完成{END}")


def _print_summary(records):
    """打印统计摘要"""
    passage_count = sum(1 for r in records if r.get("id", "").startswith("p_"))
    img_count = len(records) - passage_count
    total_rels = sum(len(r.get("relations", [])) for r in records)
    img_with_attr = sum(1 for r in records if r.get("target_attrs"))
    avg_rels = total_rels / max(passage_count, 1)

    # 实体统计
    total_ents = sum(len(r.get("entities", [])) for r in records)
    avg_ents = total_ents / max(passage_count, 1)

    print(f"\n  {HEAD}===== 统计摘要 ====={END}")
    print(f"  [总记录] {len(records)}")
    print(f"  [Passage] {passage_count} 条")
    print(f"  [图片] {img_count} 条 (有属性: {img_with_attr}/{img_count})")
    print(f"  [关系] {total_rels} (平均 {avg_rels:.1f} 条/passage)")
    print(f"  [实体] {total_ents} (平均 {avg_ents:.1f} 条/passage)")


def main():
    parser = argparse.ArgumentParser(description="CCKS 提交文件格式审查")
    parser.add_argument("--file", required=True, help="提交文件路径 (JSONL 或 CSV)")
    parser.add_argument("--csv", help="额外的 CSV 文件检查")
    parser.add_argument("--ref", default="", help="参考测试集 JSONL 路径")
    parser.add_argument("--summary-only", action="store_true", help="仅输出统计摘要")
    args = parser.parse_args()

    # 加载测试集 ID
    ref_ids = None
    if args.ref:
        ref_ids = load_test_ids(args.ref)
    else:
        # 自动查找
        for candidate in [
            os.path.join(os.path.dirname(args.file), "..", "dataset-b", "dataset", "test_b.jsonl"),
            os.path.join(os.path.dirname(args.file), "..", "dataset", "test_b.jsonl"),
            "dataset-b/dataset/test_b.jsonl",
            "dataset/test_b.jsonl",
        ]:
            expanded = os.path.expanduser(candidate)
            if os.path.exists(expanded):
                ref_ids = load_test_ids(expanded)
                break
        if ref_ids is None:
            ref_ids = load_test_ids(os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "dataset-b", "dataset", "test_b.jsonl"))

    # 检查主文件
    ext = os.path.splitext(args.file)[1].lower()
    if ext == ".jsonl":
        check_jsonl(args.file, ref_ids, summary_only=args.summary_only)
    elif ext == ".csv":
        check_csv(args.file, ref_ids)
    else:
        err(f"不支持的文件格式: {ext}，仅支持 .jsonl / .csv")

    # 额外 CSV
    if args.csv:
        check_csv(args.csv, ref_ids)

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
