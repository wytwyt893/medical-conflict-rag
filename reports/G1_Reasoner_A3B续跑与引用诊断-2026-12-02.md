# G1 Reasoner：A3B续跑与引用诊断

本次授权：仅GPU0完成原A3B最长3题Smoke→705题（Smoke复用），不重复8B，不变更模型、Prompt、证据或生成预算。CPU统一诊断4B/8B/27B/A3B引用协议，不将Gold用于修复。

## 部署与运行

- 官方revision：`0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`。
- 16个已有权重分片全SHA核验复用；仅下载缺失的`model.safetensors.index.json`、`tokenizer_config.json`、`vocab.json`，固定HF revision成功下载，无需镜像回退。
- 所有LFS文件按官方SHA256，其他文件按固定revision的Git blob SHA1校验。旧失败收据保留于`continuation_02/previous_failed_deployment.json`，新完整收据为`deployment_verified.json`。
- 原推理脚本与Hash锁不变，继续使用GPU0共享锁、两次30秒空闲和UUID核验；OOM/关键错误停止，不自动重试。输出BF16/SDPA/batch1/greedy/非思考/1024；不截断。
- tmux：`g1_a3b_continue_20261202_02`。父PID2648115，worker PID2648217。首次加载34.09秒；最长3题Smoke全部通过（27135/22314/22262 Token），已自动进入Full；reserved峰值65.07 GiB，无截断/OOM，实时完成数看状态文件。
- 运行根：`artifacts/runs/05_reasoner_ablation/g1_reasoner_overnight_20261202_01/`。本次状态在`continuation_02/status.json`，不要用旧根status判断新队列。
- 全量结束（或失败释放GPU）后自动CPU评分，输出`continuation_02/final_diagnostics/`并更新docs正式报告。不会追加实验。

## CPU诊断初步结果

13项新增测试通过；三组已完成模型的原严格成绩与旧统计完全一致。原始输出、旧metrics及报告快照保留。

| 模型 | 原严格/705 | Answer-only/705 | 唯一引用修复严格/705 |
|---|---:|---:|---:|
| 4B | 546 | 548 | 547 |
| 8B | 456 | 551 | 506 |
| 27B | 603 | 603 | 603 |
| A3B | 待完成 | 待完成 | 待完成 |

8B原117无效中95个选项正确、22个错误/弃答；61题可合法修复，其中50题正确。其余56题：53题歧义、2题歧义兼未知、1题未知引用。一个Chunk含多个Evidence时不能猜成某个E编号，也不将整块映射为全部Evidence。引用修复只验证身份，不证明医学支持关系。

Answer-only仍要求原始JSON及正常结束，只去掉引用有效性要求。可映射规则不读取Gold，先生成并保存逐条映射结果，再加载Gold评分。三种口径分别用同口径4B比较。700题共同输入子集排除原4B同5题超预算且无raw，实际截断0题。

CPU初次出表发生相对路径转绝对路径错误，模型调用与评分计算不受影响；原部分输出留在`initial_diagnostics/`，修复后的正式初步诊断在`initial_diagnostics_02/`。最终任务已绑定修复后诊断代码Hash与测试通过标记。

## 查看命令

```bash
cd /data/wyt/medical_conflict_rag
# GPU逐题进度
tail -f artifacts/runs/05_reasoner_ablation/g1_reasoner_overnight_20261202_01/continuation_02/worker.log
# 当前完成题数与阶段
cat artifacts/runs/05_reasoner_ablation/g1_reasoner_overnight_20261202_01/qwen_a3b/status.json
# 下载、核验、最终CPU评分日志
tail -f artifacts/tmux/g1_a3b_continue_20261202_02/run.log
# 最终报告
cat docs/G1_Reasoner消融-2026-12-02.md
```

脚本：`experiments/05_reasoner_ablation/continue_a3b_20261202.py`、`launch_a3b_continue.sh`、`diagnose_reasoner_citations.py`；测试`test_citation_diagnostics.py`。本批仅单次启动，不得重复运行launcher；失败续跑前需检查已完成记录。
