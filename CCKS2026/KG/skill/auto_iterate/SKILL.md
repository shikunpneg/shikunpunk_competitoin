# CCKS B榜 自动迭代 SKILL

## 目标
**从 0.19 迭代到 0.5** - 全自动版本路由 + 健康检查

## 9 步版本路线图

| 版本 | 任务一策略 | 任务二策略 | 目标分 | 触发条件 |
|------|----------|----------|--------|---------|
| **当前** v1.0 | Ollama qwen2.5:7b | 瞎猜type | **0.19** | baseline |
| **v4.0** | entities 复用 + **relations 强prompt** (20+条) | 复用 v2.2 | 0.25 | 分数 < 0.22 |
| **v5.0** | jieba规则 + BERT 融合去重 | 加 jieba fallback | 0.30 | 0.22-0.27 |
| **v6.0** | Qwen2.5-14B/32B 跑全量 | 同样提升 | 0.35 | 0.27-0.32 |
| **v7.0** | LoRA 微调 BERT (扩数据) | Qwen-VL 真看图 | 0.40 | 0.32-0.37 |
| **v8.0** | 任务一加验证集 (5-fold) | 加 rule 后处理 | 0.45 | 0.37-0.42 |
| **v9.0** | 集成 v6+v7+v8 | 集成 v7+v8 | 0.48 | 0.42-0.45 |
| **v10.0** | 全量数据二次微调 | 集成 | **0.50** | 0.45+ |

## 使用方法

### 一次性启动迭代
```bash
# 启动自动迭代（每版本完成后自动检查 + 启动下一版本）
python skill/auto_iterate/auto_iterate.py
```

### 手动启动单个版本
```bash
# 启动 v4.0
python skill/auto_iterate/run_version.py v4.0
```

### 实时监控
```bash
# 每30秒看一次健康状态
python skill/auto_iterate/health_check.py --watch
```

### 提交分数
```bash
# 提交后输入分数，自动选择下一版本
python skill/auto_iterate/auto_iterate.py --submit-score 0.25
```

## 核心特性

1. **自动版本路由** - 提交分数后自动选下一步
2. **健康检查** - 提交前查 cache/CSV/字段完整性
3. **失败回退** - 当前版本 < 上一版本时回退
4. **状态持久化** - 写 `state.json` 记录进度
5. **时间控制** - 每版本有 max_time，超时跳过

## 文件清单

```
skill/auto_iterate/
├── SKILL.md              # 本文件
├── auto_iterate.py       # 主调度
├── run_version.py        # 单版本启动
├── health_check.py       # 健康检查
├── state.json            # 状态
├── versions/
│   ├── v4_relations.py   # v4.0: relations 强prompt
│   ├── v5_ensemble.py    # v5.0: jieba+BERT 融合
│   ├── v6_bigllm.py      # v6.0: 14B/32B
│   ├── v7_lora.py        # v7.0: LoRA + VL
│   ├── v8_validate.py    # v8.0: 验证集
│   ├── v9_stack.py       # v9.0: 集成
│   └── v10_finetune.py   # v10.0: 全量微调
└── logs/
    └── iter_*.log
```

## 当前状态

- **最新分数**: 0.19 (v1.0/v2.3)
- **当前版本**: v3.0 (已合并但未提交)
- **下一目标**: v4.0 - 强prompt relations
