# RAG 检索评测

本目录是项目的离线回归评测集，用于量化 FAISS 检索是否找回了回答所需的证据。

## 当前基线

- 评测日期：2026-09-23
- 测试问题：20 道，覆盖 8 个浙江城市
- 检索参数：`k=3`，使用 `text-embedding-v4`
- **Evidence Hit@3：95.0%（19/20）**
- Source Hit@3：100.0%（20/20）
- MRR@3：0.9000
- 平均证据词覆盖率：97.5%
- 未命中用例：`qa_018`（金华双龙洞）

这里的 **Evidence Hit@3** 指：前 3 个检索片段中包含预期攻略文件，并且至少命中该题标注的关键证据词。该指标只衡量检索证据是否命中，不等同于最终回答准确率。

## 为什么单独测检索

`rag_service.py` 的最终回答还会经过大模型总结。如果只评测最终回答，无法区分错误来自：

1. FAISS 没有检索到正确资料；
2. 检索到了资料，但模型总结错误；
3. 提示词约束不完整。

因此本评测直接调用 FAISS，不经过通义千问生成答案。

## 文件说明

```text
eval/
├── questions.jsonl       # 人工标注的问题、目标文档和证据词
├── evaluate.py           # 批量评测脚本
├── README.md             # 评测口径和运行说明
└── results/
    ├── results.jsonl     # 每题的完整 top-k 片段与命中结果
    ├── results.csv       # 方便查看和筛选的表格结果
    └── summary.json      # 指标汇总
```

`questions.jsonl` 中每条数据包含：

```json
{
  "id": "qa_001",
  "category": "景点",
  "question": "杭州西湖环湖路线有哪些经典打卡点？",
  "expected_sources": ["杭州旅游攻略.txt"],
  "expected_terms": ["断桥残雪", "苏堤春晓"],
  "min_term_matches": 2
}
```

## 运行方式

从项目根目录运行：

```powershell
D:\my_project\.venv\Scripts\python.exe eval\evaluate.py --k 3
```

也可以使用 `uv`：

```powershell
uv run python eval/evaluate.py --k 3
```

只校验测试集、不调用 API：

```powershell
D:\my_project\.venv\Scripts\python.exe eval\evaluate.py --check-only
```

临时运行前 5 题：

```powershell
D:\my_project\.venv\Scripts\python.exe eval\evaluate.py --limit 5
```

## 指标定义

设测试问题总数为 `N`，成功命中证据的问题数为 `H`：

```text
Evidence Hit@k = H / N
```

- `Evidence Hit@k`：目标文档和足够证据词都出现在前 `k` 个片段中。
- `Source Hit@k`：只要求预期文档出现在前 `k` 个片段中，不检查具体证据词。
- `MRR@k`：命中证据所在排名的倒数平均值，越接近 1 越好。
- `平均证据词覆盖率`：每个问题在最佳检索片段中命中的证据词比例。

不要把这组结果表述成“最终回答准确率 95%”。面试时应准确表述为：

> 我构建了包含 20 道题的回归评测集，为每个问题人工标注目标文档和关键证据。当前 FAISS top-3 的 Evidence Hit@3 为 95%，MRR 为 0.9。

## 失败案例分析

`qa_018` 的问题“金华双龙洞有什么特色体验，门票大约多少？”的正确答案包括：

- 双龙洞可卧舟进洞；
- 门票约 90 元。

当前 top-3 检索到了同属金华攻略的交通、行程、注意事项和其他景点片段，但没有召回包含“卧舟进洞 + 90 元”的目标分片。这说明仅命中正确文档不代表命中回答所需证据，也说明当前 200 字符分片对这一类“景点特色 + 门票”组合问题不够稳定。

可继续验证的优化方向：

- 对比 `k=3` 与 `k=5`；
- 调整 `chunk_size` 和 `chunk_overlap`；
- 按攻略章节保留更完整的语义边界；
- 增加混合检索或重排序。

每次调整后都重新运行同一套测试，并保留原始基线，避免只挑好看的结果。
