# 独立环境准备

## 2026-11-05 当前可用环境

| 环境 | 用途 | 当前验证 |
|---|---|---|
| artifacts/envs/inference | BGE、医疗SetR、Qwen三职责及多轮链路 | Python3.11.15/torch2.8.0+cu128/Transformers4.57.1；真实A100推理与190段索引、完整问答已运行 |
| artifacts/envs/documents | 原始PDF逐页文本和原生目录准备 | Python3.11.15/pypdf6.21.4/fonttools4.68.0；两版NIH指南1254页CPU整理完成 |

主推理环境未因文档/图源码准备而重装。documents是独立venv，不共享site-packages；固定wheel哈希见documents-requirements.lock，初版详情artifacts/envs/documents/environment.json，追加研究论文字体支持后的详情environment_with_fonts.json；原临床1254页提取未覆盖。原inference/environment.json里的gpu_inference_verified=false是10月30日CPU安装记录，保持原样；后来GPU验证以各独立run为准。当前124项CPU测试通过，CPU测试不加载模型或初始化GPU。

Qwen的10个推理文件已与既定HF commit核验；.gitattributes和ModelScope额外configuration.json差异已登记，不重下载权重。Llama受控底座未下载，仍用Qwen提示词Judge，非官方微调Judge复现。用户已授权夜间必要GPU推理测试、脚本和探索准备，无训练授权。

MedGraph官方旧环境尚未安装或执行：Python3.10.9/torch2.4.0/Transformers4.44.0等与本工程Qwen环境不同，后续必须独立处理，不能覆盖主环境。Neo4j/APOC/GDS、官方外部LLM/embedding提供方及原文锚点仍未就绪；当前只做固定源码/假数据库接口检查。TreeRAG作者仓库未确认，不因CPU遍历fixture存在就称官方环境已部署。

以下为带日期的历史安装与审计记录，不覆盖上面的当前状态。

2026-10-30：`environment_setup_20261030_01`已完成，工程内 `artifacts/envs/inference/` 通过CPU依赖验收。Python3.11.15、包隔离，底层解释器只读引用本机已有Python，其外部路径只登记于被忽略的local.toml；没有修改旧SetR环境或全局Conda/CUDA。

| 文件/目录 | 用途与状态 |
|---|---|
| artifacts/envs/inference/ | 首版BGE/SetR/Qwen共用环境；CPU依赖验收通过 |
| inference-requirements.txt | 固定直接依赖的安装入口 |
| inference-requirements.lock | CPU验收成功后生成的完整已安装版本记录 |
| artifacts/envs/inference/environment.json | CPU检查结果和版本，gpu_inference_verified=false |

验收包括pip依赖检查、AutoModel/AutoModelForCausalLM/PEFT/SentenceTransformer等库/类导入与CPU张量运算，**未加载模型或运行GPU**。主要版本为PyTorch2.8.0（CUDA12.8运行库）、Transformers4.57.1、PEFT0.18.0、sentence-transformers5.1.2；完整版本以lock/environment.json为准。GPU推理兼容性仍待批准后验证。首版未装vLLM、FlashAttention、Pyserini/Java、TRL或图数据库。

安装入口保留如下，当前已完成，不需要再次运行：

```bash
bash scripts/prepare_environment.sh --create-only
bash scripts/prepare_environment.sh --install
```

脚本使用PyPI官方源、项目内缓存/临时目录，隐藏GPU并禁止HF自动联网；失败时停止，不自动重启。源码已独立固定于third_party/S2G-RAG-checkout，27文本blob/24 Python AST复核通过，原快照保留，未执行上游代码。核验结果在安装run目录的source_check.json。

## 2026-10-30 模型与替代判断器现状

- BGE-M3的13文件约2.30GB已下载并核对固定HF身份，本机路径已登记。Qwen3-4B-Instruct-2507官方ModelScope分发14文件约8.06GB已下载并核对分发SHA256；HF固定commit逐文件对齐仍待完成，暂存不冒充HF核验版本。
- 原公开下载任务整体failed：完成BGE/Qwen后，在S2G LoRA配置请求时TimeoutError，LoRA二进制未下载，0字节partial和原始日志保留；没有重启。历史下载清单仍在experiments/01_baseline/01_assets_and_environment/public_downloads.json，下载脚本默认跳过当前deferred/unavailable资产。
- 用户的Meta Llama 3.2访问申请已被Rejected。用户明确选择复用Qwen作prompt-only充分性/缺口判断器，并与提取、回答共享一份权重；不加载原Llama LoRA，不新增训练，不认证或绕过Llama访问拒绝。原官方微调判断器复现延后。
- 该方案是S2G流程工程基线。官方inference入口强制加载LoRA，不能仅换SUFF_BASE_PATH到Qwen后原样运行；需要本工程独立接入提示词、解析和循环，并检查判断质量。CPU环境通过不代表上述实现或推理已通过。
- HF直连失败与账号拒绝分别记录；GitHub/PyPI/ModelScope公开接口此前可达。凭据不进入聊天、日志或Git，不修改全局网络、驱动、Conda/CUDA。当前没有GPU授权。

查看日志（任务已退出后tail -f会继续等待新行）：

```bash
tail -n 100 -f /data/wyt/medical_conflict_rag/artifacts/runs/01_baseline/01_assets_and_environment/environment_setup_20261030_01/run.log
tail -n 100 -f /data/wyt/medical_conflict_rag/artifacts/runs/01_baseline/01_assets_and_environment/public_model_download_20261030_01/run.log
```

Ctrl+C只退出日志查看。当前不新增模型或重装环境，接下来是版本对齐与CPU接口。下列静态审计为当时记录，不覆盖上述最新状态。

## 2026-10-30 模块复查

本次CPU复查记录集中在 `artifacts/runs/01_baseline/01_assets_and_environment/cpu_asset_audit_20261030_01/`，没有启动模型推理或GPU。

| 模块 | 当前基线需要的库/接口 | 实测结果 |
|---|---|---|
| BGE-M3 dense检索 | torch2.8.0、transformers4.57.1、sentence-transformers5.1.2、numpy2.2.6 | 库及XLMRobertaModel类导入通过，本地fast tokenizer分词通过 |
| 三轮SetR | torch、transformers、accelerate1.11.0、LlamaForCausalLM | 类导入、只读tokenizer分词与chat template格式化通过；未加载权重 |
| Qwen判断/提取/回答 | 同一套torch/transformers/accelerate，Qwen3ForCausalLM、tokenizers0.22.2 | 类导入、本地tokenizer和chat template通过；HF固定版本对齐待完成 |
| 数据与评测 | 标准库json/tomllib、pandas2.3.3、scikit-learn1.7.2 | 导入通过；99数据文件存在且大小匹配，清单SHA256匹配；cpgQA问题/标签/语料引用通过 |
| 适配器、记忆和循环 | 主要使用Python标准库 | 第三方依赖不缺；本工程实现尚未编写，src当前仅__init__.py |

所有上述第三方包实际位于 `artifacts/envs/inference/lib/python3.11/site-packages/`，包隔离保持有效。此次pip check再次通过，检查前后CUDA均未初始化。模型文件检查仅确认配置、tokenizer和分片存在/大小及既有下载记录；没有重新计算旧checkpoint整份权重哈希。

尚未做本工程包的本地安装，普通解释器路径下不可直接import。本机base Python为3.13.11，首版模块使用工程独立3.11.15解释器；旧SetR环境仅只读提供底层Python，不向其安装包。已有contracts/adapters/pipeline/simulation/data/retrieval共享模块，26项循环、10项数据、16项检索边界CPU测试共52项通过；检索沿用已有NumPy，无新依赖。测试与CPU入口仅在当前进程加入src路径，不要求用户手动安装新环境或包；CPU检查不导入模型库。当前唯一任务队列见docs/plan.md第1—3节。

FAISS、Pyserini、TRL、vLLM、FlashAttention、sentencepiece、fire当前未装。现方案使用NumPy平面检索、Transformers推理和已验证的fast tokenizer，不依赖它们；官方BM25/训练入口所需的Pyserini/Java/TRL等属于延后路线，不能因此宣称原官方所有入口已可运行。

目前没有需要用户手动执行的额外模型下载或重装环境任务。Qwen版本核对与CPU接口可并行推进；如核对发现文件差异，先报告再决定补充文件或固定分发版本，不自动重新下载全部权重。GPU阶段仍另行批准。

## 2026-10-29 静态审计进度

S2G 文本源码快照固定于 `a891e5652a8521e4ddbea1fa76771ff6819819e7`，位于 `third_party/S2G-RAG/`，未导入或执行。其 `requirements.txt` 没有版本锁定、含重复 torch/fire，且缺少源码实际使用的 openai、pyserini、pysbd（可选回退）、trl（训练）等；README 的安装列表也不是经过本机验证的锁文件。初期推理不安装无关的训练/视觉包，按真实调用路径确认依赖。

本机当前 CPU 检查使用 Python 3.13.11；当前 PATH 未发现 Java 或 nvcc。不能因此改动全局 Java/CUDA，也不能据此认定机器不存在其他本地工具；BM25 路线所需 Java、推理用 Python 与 PyTorch/CUDA/PEFT 组合待后续工程内环境审计。此检查未调用 GPU 或加载权重。

用户要求先比较 embedding、S2G 判断器与回答模型，当前先做模型调研，再决定推理环境。Qwen3.5 等新架构的依赖不能直接套用旧 SetR 环境；模型卡中的安装示例也不作为已验证版本。CPU环境与推理环境是否拆分尚未定型。

已确认的 S2G 适配事项：官方 E5 使用 mean pooling 和 query/passage 前缀，Qwen3-Embedding 使用不同的 query instruction 与 last-token pooling；只换模型路径不构成正确适配。源码的 GPT 分支还分别读取 `CHATANYWHERE_API_KEY` 和 `OPENAI_API_KEY`，存在入口检查与实际调用不一致，未来若使用该分支需显式处理；当前没有外部 API 调用。

官方 evaluator 固定取前1000个唯一 ID；judge/证据提取 JSON 解析失败会被转成“不充分”或空证据且未保留独立异常状态。医疗适配必须保留原始输出并区分解析失败，不直接继承这些处理。固定版本的树中未发现许可证文件；许可确认、实际运行与环境兼容性均未完成。
