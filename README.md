# Medical Conflict RAG

顶会论文导向的医疗RAG Agent工程，以医疗数据冲突判断/推理为研究入口，结合TreeRAG/MedGraphRAG与SetR-S2G思路。首版真实工程链路已运行：BGE→三轮SetR→Qwen提取→S2G式充分性/缺口循环→Qwen回答；首批10题保存完整真实记录并通过来源/引用完整性核查，1题预算耗尽仍不充分。医学回答正确性和研究创新仍待验收。**优先候选 A：结构表示不变的证据集合选择。**

2026-11-05夜间工程任务已完成：5批完整运行共110次题目执行、50道不同问题、101条格式有效回答，595次生成调用；113项CPU测试及全部110次缓存重放检查通过。短引用编号的可选接口使A10题有效回答8→9、B40题35→39；仍有Judge类别异常及轮数耗尽，未证明医学正确率或A/B优劣。[集中验收结果](artifacts/runs/01_baseline/07_acceptance_and_replay/overnight_acceptance_20261105_01/result.json)。

研究准备：两个ConflictMedQA profile已固定下载/审计，但正式版本、原建议分组和知识时点未定；两版NIH指南1254页、40组空白复查表及仅供来源审核的BGE页级搜索已准备，未进入正式QA。TreeRAG作者仓库待提供，MedGraph仅源码/接口审计，均未接入完整推理。TreeRAG链接、ADA2025下载和临床协助信息按用户要求记入plan2.1.2 TODO，暂缓等待补充。无训练、commit/push或HF上传。

2026-11-05白天：A策略新增显式逐轮文档顺序视图，真实同10题回归完成（9条格式有效，1条Judge异常；另1题预算耗尽仍有回答但证据不足），来源/元数据审计及新10次CPU缓存重放通过。当前124项CPU测试通过。后续每批GPU任务须用户明确批准，配置已清空授权；文档输出顺序不等于证据句子优先级或跨轮可信排名。

## 入口

| 项目 | 位置 |
|---|---|
| GitHub 代码仓库 | https://github.com/wytwyt893/medical-conflict-rag （Private） |
| HF 数据仓库 | https://huggingface.co/datasets/wyt1177/medical-conflict-rag-data （用户已创建，暂不上传） |
| 按主题查实验、配置和结果 | [experiments/README.md](experiments/README.md) |
| 工程计划 | [docs/plan.md](docs/plan.md) |
| 唯一任务队列 | [第1—3节：真实基线→研究机制→受控实验](docs/plan.md#1-搭好真实可运行的完整基线)；第4节仅参考 |
| 模型下载、源码与复现清单 | [docs/plan.md：4.1](docs/plan.md#41-模型下载与复现清单) |
| 模型安排与后续步骤结构图 | [docs/plan.md：4.1.1](docs/plan.md#411-模型安排结构图) |
| 工作目录与存放约定 | [docs/plan.md：4.2](docs/plan.md#42-工作目录规划) |
| 模型来源与环境记录 | [docs/plan.md：4.3](docs/plan.md#43-实际执行进展固定来源与准备独立环境) / [envs/README.md](envs/README.md) |
| 三状态、双策略接口与CPU模拟 | [docs/plan.md：4.6](docs/plan.md#46-三状态双策略接口与cpu模拟) |
| 固定数据与真实单题数据流 | [docs/plan.md：4.7](docs/plan.md#47-最新进度与真实cpgqa数据流2026-11-05) |
| 新会话交接（研究方向、SetR资产、当前进度） | [docs/handoff.md](docs/handoff.md) |
| 模型与数据登记 | [configs/assets.toml](configs/assets.toml) |
| 上游来源与复现状态 | [configs/upstreams.toml](configs/upstreams.toml) |
| 实验配置草案 | [configs/pipeline.toml](configs/pipeline.toml) |
| 本机路径示例 | [configs/local.example.toml](configs/local.example.toml) |
| 已移植的SetR历史数据 | [data/README.md](data/README.md) / [configs/data.toml](configs/data.toml) |

## CPU 初始化与检查

使用 Python 3.11 或更新版本；当前脚本只依赖标准库，无需安装 PyTorch、vLLM 或任何模型。

```bash
cd /data/wyt/medical_conflict_rag
python3 scripts/check_project.py --init-dirs
python3 scripts/check_project.py
```

读取与当前共享源码相符的已保存真实推理验收证据（本命令仍不加载模型）：

```bash
artifacts/envs/inference/bin/python -I -B scripts/check_project.py \
  --runtime-run artifacts/runs/01_baseline/06_document_order/pipeline_smoke_A_document_order_20261105_01
```

`engineering_pipeline_executable=true`表示已有共享源码相符的真实工程记录及完整性核查；`research_pipeline_ready=false`表示正式冲突数据、语义验收和科研证据尚未就绪。兼容字段`pipeline_ready`仍指正式科研评测就绪，不能用它否定已经运行的工程链路。

首次克隆后，复制 `configs/local.example.toml` 为 `configs/local.toml`，填写本机资产路径。
`local.toml` 被 Git 忽略。后续命令可从任意工作目录执行，检查脚本按自身位置定位工程。

检查覆盖：TOML 解析、内部路径边界、上游版本登记状态、现有模型的配置/tokenizer/权重分片完整性。
只读取小型元数据与文件状态，不加载权重、不使用 GPU、不生成 embedding、不访问 HF。
本命令不重新加载模型；执行证据来自已完成run。独立CPU校验已核对BGE/Qwen选定文件完整内容，并记录二轮/三轮SetR完整文件指纹；其他备选仅做元数据检查。文件校验不能代替推理验收或官方复现。旧run源码快照仍可审核，但不能替代当前新增接口的执行证据。

## 已完成的CPU接口与模拟（1.0.3）

```bash
artifacts/envs/inference/bin/python -I -B -m unittest discover -s tests -v
```

当前124项CPU测试通过，覆盖循环/数据/检索/模型端口、论文公式、结构溯源、参考span、短引用映射、Tree遍历fixture、claim登记草案和缓存重放。两种循环共用Candidate History、Working Set、Evidence Memory及外部Conflict Registry；A按本轮检索选择并累计证据，B联合旧新重选并发布当前提取证据视图。默认未选定唯一科研策略或旧新比例。

以下命令只使用虚构的CPU脚本返回值；6/4是显式演示参数，不是科研默认值。输出目录须使用未存在的编号：

```bash
artifacts/envs/inference/bin/python -I -B experiments/01_baseline/02_data_and_cpu_interfaces/cpu_smoke.py \
  --output artifacts/runs/c0_loop_smoke_manual_01 --strategy both \
  --old-max 6 --new-min 4 --pool-order old_first --novelty retrieval_batch
```

已完成示例位于 `artifacts/runs/01_baseline/02_data_and_cpu_interfaces/c0_loop_smoke_20261030_01/`，含manifest、逐轮traces.jsonl、A/B最终状态和result.json。模拟不导入torch/Transformers，不读取权重或实际QA数据，不联网、不训练、不使用GPU。当前项目包未做本地安装，测试/实验入口只在当前进程加入工程src路径。

1.0.4已固定artifacts/data/prepared/cpgqa_engineering_v1：190段原文、1097道原问题、独立的原始标签，未新增划分或改写答案。真实cpgQA单题的两轮脚本示例在artifacts/runs/01_baseline/02_data_and_cpu_interfaces/cpgqa_dataflow_example_20261105_01；输入为真实问题/正文，模型返回仍是模拟，不是实际问答结果。

该示例的result.zh.jsonc为逐行中文注释阅读版，全部值与result.json相同；原JSON保持字节不变，供程序读取。

```bash
artifacts/envs/inference/bin/python -I -B experiments/01_baseline/02_data_and_cpu_interfaces/prepare_cpgqa.py \
  --output artifacts/data/prepared/cpgqa_engineering_v1 --verify
```

## BGE检索接口与CPU检查（1.2.1）

retrieval.py已提供本地BGE显式加载、CLS/L2向量接口、带身份校验的NumPy索引、Top20候选与来源返回。导入不会加载模型；真实编码仅在显式调用BgeM3Encoder.from_local时发生，不自动联网下载、不静默截断或重试。

```bash
OPENBLAS_NUM_THREADS=1 artifacts/envs/inference/bin/python -I -B \
  experiments/01_baseline/03_bge_retrieval/retrieval_cpu_smoke.py \
  --output artifacts/runs/bge_interface_cpu_manual_01
```

输出目录须不存在。早期CPU结果artifacts/runs/01_baseline/03_bge_retrieval/bge_interface_cpu_20261105_02使用明确标记的假向量，不能作语义检索结果。当前另有真实BGE索引artifacts/indexes/cpgqa_engineering_v1/bge_m3_bf16_20261105_01及独立1097题查询向量；真实检索覆盖结果在artifacts/runs/01_baseline/03_bge_retrieval/cpgqa_retrieval_evaluation_20261105_01，Top20参考段命中1030/1097。该数是历史单指南资料的段落覆盖，不是答案准确率或独立医疗冲突成绩。

## 目录

| 路径 | 内容 | 进入代码 Git |
|---|---|---|
| `configs/` | 项目级资产、上游版本、数据与Pipeline配置；本机路径单独保存 | 是，排除 local.toml |
| `src/medical_conflict_rag/` | 后续共享 Python 实现 | 是 |
| `experiments/01_baseline/` | 第1节：按主题组织工程脚本、实验配置、结果入口及用途清单 | 是，results只保存相对链接 |
| `experiments/02_research/` | 第2节：正式数据、指南、顺序诊断、树图及冲突接口准备 | 是，results只保存相对链接 |
| `scripts/` | 工程检查及后续少量启动工具 | 是 |
| `tests/` | 后续接口、标签隔离、续跑等 CPU 测试 | 后续新增测试 |
| `envs/` | 经过验证的环境说明与依赖锁定文件 | 是 |
| `docs/` | 方法设计和最终正式评测记录 | 是 |
| `third_party/` | 独立下载的上游代码副本 | 否 |
| `data/` | 移植的SetR历史数据，按数据集与训练轮次组织 | 否 |
| `artifacts/data/` | 后续新任务的原始与派生数据 | 否 |
| `artifacts/models/` | 新下载模型；已有 SetR 资产只引用原路径 | 否 |
| `artifacts/indexes/` | 向量、树、图索引 | 否 |
| `artifacts/runs/` | 逐题预测、检索轨迹、指标和日志 | 否 |
| `artifacts/cache/` | HF、编译及临时缓存 | 否 |
| `artifacts/envs/` | 后续独立 Python 环境 | 否 |

`--init-dirs` 只在工程内创建缺失目录，可重复运行，不复制配置、不覆盖文件、不安装环境。

新模型按 `artifacts/models/<资产ID>/<revision>/` 存放，官方源码在 `third_party/`，我们自己的模块在 `src/medical_conflict_rag/`。
现有SetR权重继续通过本机配置只读引用原路径。`data/`保留已移植的历史数据，新数据和派生版本进入`artifacts/data/`，单次实验结果集中在`artifacts/runs/<阶段>/<主题>/<run_id>/`，从相应实验目录的`results/`进入。

## 模块边界

知识库 → Retriever 候选 → SetR 选择/排序 → 证据累计 → S2G 判断信息是否充分。
信息不足则构造下一轮查询；信息充分或预算耗尽后调用最终回答模型。
树/图模块提供可替换的检索后端，embedding 作为独立资产管理。

本工程有独立CPU模拟入口及真实模型smoke入口experiments/01_baseline/04_pipeline_qa/run_smoke.py，后者按experiments/01_baseline/04_pipeline_qa/smoke.toml执行先1题再累计10题的工程检查。1.2/1.3首版接口与CPU检查完成，实际GPU/问答结果以单次run为准；代码可执行不等于已验收。此前GPU测试均已结束；后续每批用卡必须先报告并获用户明确批准，研究变更交用户审核，训练未授权。
SetR 二轮/三轮保留独立资产名，用户已指定三轮作为首版工程起点，最终科研版本仍未定。
近期先跑通普通检索＋SetR＋S2G式循环＋回答，树/图和多模型比较延后。BGE/Qwen已下载、环境CPU依赖通过；Qwen的10个推理文件已与固定HF版本匹配，.gitattributes差异及ModelScope额外configuration.json已登记，不声称分发包完全一致。Llama被拒后复用同一Qwen承担提示词充分性判断、提取和回答，不加载原LoRA、不新增训练；不是官方微调判断器复现。真实smoke已具备执行条件，完整研究系统尚未验收。

## 运行与版本

每次正式运行独立保存 `config.toml`、`manifest.json`、`run.log`、
`traces.jsonl`、`predictions.jsonl`、`metrics.json` 和 `review.jsonl`。
manifest 记录代码 commit/未提交改动、数据校验值、模型与 tokenizer 版本、prompt、环境和采样参数。
本地路径、官方模型 ID、上游 commit 是三种不同信息，不能互相替代。

原始资料保留来源与版本；没有日期或版本的资料使用缺失值，不推断或虚构。
ConflictMedQA 的题目/标签与可检索知识库分开；按原始建议及其场景、正误变体分组审核划分。

所有 commit、push、HF 上传由用户手动审核。既有 SetR 仓库、checkpoint 和其他研究者目录保持原位。
