# AD-L

使用 LangChain 接入模型，LangGraph 执行通信流程，PyTorch 学习边权重。
默认共 5 个智能体，依次为 Math Solver、Mathematical Analyst、Programming Expert、Inspector、FinalRefer。前 4 个参与讨论，最后一个汇总。可在「实验工作台」或「训练与评测」设置 2～32 个初始智能体，总数包含 1 个汇总节点。

## 启动评测平台

从 GitHub 克隆项目或下载 ZIP 后解压。安装 **CPython 3.10–3.12**，推荐 3.11，然后在项目目录运行启动入口。

| 系统 | 启动方式 |
| --- | --- |
| macOS（Apple Silicon） | 双击 `启动评测平台.command`，或运行 `python3 launch_platform.py` |
| Windows（x64） | 双击 `start-platform.bat`，或在 PowerShell 运行 `py -3.11 launch_platform.py` |
| Linux | 运行 `python3 launch_platform.py`。若系统缺少 `venv`，先安装发行版提供的 Python venv 组件 |

首次启动需要联网，启动器会在项目内创建 `.venv` 并安装依赖。安装结束后会打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。使用期间请保持启动终端打开。可以添加 `--no-browser` 只启动服务，或用 `--port 8766` 换端口。

如果已在 Conda 或其他 Python 环境装好依赖，可在该环境直接运行 `python platform_server.py`。**Intel Mac** 可用 Conda 安装相同版本的 CPU PyTorch，再启动平台。

```bash
conda create -n ad-l --override-channels -c conda-forge python=3.11 pytorch-cpu=2.5.1 pip
conda activate ad-l
python -m pip install -r requirements.txt
python platform_server.py
```

每位使用者都在自己的电脑上运行平台，项目自带 GSM8K、AQuA、SVAMP 和 MultiArith 数据。首次打开即可用模拟模型运行实验。需要使用真实模型时，在「智能体与模型」填自己的服务地址和 API 密钥。

- 实验工作台设置智能体数量、讨论轮数、初始边权重与随机种子。运行记录展示每道题实际使用的通信图。
- 智能体与模型页面可为每个节点自定义角色名称和职责，并设置服务类型、模型名称、API 地址和密钥。也可按当前团队的节点 ID 导入 `configs/agents.json` 与本地 `.env` 中对应的 API 配置。
- 训练与评测页面选择数据集与参数，点击按钮启动任务，查看进度、损失和逐题结果，并可取消任务。
- 测试集评测可选择已训练检查点，应用其团队设置，与初始拓扑进行同题、同模式对照。
- 运行记录保存实验状态、训练检查点和完整调用记录，支持浏览器下载结果 JSON 和检查点。

平台默认使用本地模拟。使用真实模型时，在页面保存各节点配置与密钥，再勾选本次任务允许真实 API 调用。运行计划会展示调用上限。模拟或混合后端的结果标为诊断指标，全部为真实模型时计算评测正确率。

平台设置、密钥和实验记录位于 `platform_state/`，该目录已加入 Git 忽略规则。密钥以本地明文保存。macOS 和 Linux 上目录权限为 `0700`，设置文件权限为 `0600`。Windows 上遵循本地目录的访问权限。平台绑定本机回环地址，适用于本机单用户实验。取消任务会等待当前模型请求结束，并保留成功训练步骤的检查点。

```bash
conda activate ad-l
python -m pip install -r requirements.txt
python run.py
python run.py --agents 8 --rounds 3 --seed 42
python run.py --task "3 + 2?" --plan
```

`run.py` 和 `train.py` 都可用 `--agents` 设置初始人数，包含汇总者。增加数量时循环分配四种讨论角色示例，`--roles "Math Solver" "Mathematical Analyst" "Programming Expert" "Inspector"` 可为各讨论节点选择默认示例。

### 自定义角色职责

在 **智能体与模型** 中，打开节点卡片，填写「角色名称」和「角色职责」，再点击「保存智能体配置」。每个讨论节点和 `final` 都可以独立编辑。填写职责会替换该节点的内置系统提示词和 few-shot 示例。清空职责即恢复默认示例。角色名称显示在拓扑图与调用记录中。

系统按拓扑给节点传入题目和可见回答，`final` 负责提交团队的最终答案。训练或评测时，自定义 `final` 会自动收到当前题型的判分格式。应用检查点会载入当时保存的职责，也可以在同一拓扑上修改职责后另跑一组评测。

命令行用 `--role-prompts` 指定一个按节点 ID 编写的 JSON 文件。`name` 和 `instructions` 均为可选，省略的节点使用默认示例。可将以下内容保存为 `roles.json`。

```json
{
  "agent_1": {"name": "任务分析员", "instructions": "识别题目目标与约束，列出需要解决的问题。"},
  "agent_2": {"name": "证据核验员", "instructions": "根据题目和已有回答核验证据，指出有依据的结论和信息缺口。"},
  "final": {"name": "结论编辑", "instructions": "整理可见回答，给出清晰结论，并说明影响结论的不确定性。"}
}
```

```bash
python run.py --agents 3 --role-prompts roles.json --task "比较两种课程安排，给出选择依据。"
python train.py --agents 3 --role-prompts roles.json --datasets gsm8k --output checkpoints/custom-roles.pt
python run.py --checkpoint checkpoints/custom-roles.pt
```

`run.py --checkpoint` 默认恢复保存的职责。显式传入 `--role-prompts` 时使用指定文件的配置。

### 按题选图

单题运行与评测根据题目自动选择通信图。内部候选包括边权采样、精简协作、链式协作和星式协作。没有适用的选图模型时，简单算式使用精简协作，技术关键词和核验关键词分别倾向于星式和链式，其余题目使用边权采样。精简协作在每轮选一名讨论者，优先匹配题目与角色。所有候选都受检查点的节点掩码和边掩码约束。

训练保留 REINFORCE 边权更新，每道训练题额外执行一个轮换的候选图，记录对错及模型返回的 Token 用量。检查点保存从真实模型训练记录拟合的轻量选图模型。评测前模型对候选路由预测正确率和 Token 成本，并选择一个执行。选图只读取题目和团队配置，不读取测试答案，也不产生额外的模型请求。模型或角色配置变更、旧检查点和模拟运行会使用题目规则。界面仍可按检查点进行两组同题对照。

首次运行可用 `python run.py --task "计算 3 + 2"`，添加 `--plan` 可查看调用计划。使用含选图模型的检查点时，计划显示调用上限，实际执行时核对模型配置并记录所选图。

### 节点剪枝

在 **训练与评测 → 拓扑训练** 设置「每轮剪除节点数」。训练先更新完整团队的边权，结束后按各轮节点相连的有效边平均权重从低到高剪节点，再按配置剪剩余边。分数相同按节点编号排序。每轮至少保留一个讨论节点，最终汇总者始终执行。检查点记录每轮保留的节点，并可直接用于评测。

评测用检查点已有的节点掩码限制候选，并按该掩码计算调用上限。默认四个讨论节点、两轮，每轮剪一个后，单题调用上限从 9 次降到 7 次。

```bash
python train.py --datasets gsm8k --node-prune-count 1 --prune-rate 0 --output checkpoints/node-only.pt
python run.py --checkpoint checkpoints/node-only.pt
```

设置节点剪枝数或边剪枝比例为 0，可进行不同剪枝方式的对照。

### 训练与数据

训练入口默认混合本地 GSM8K、AQuA、SVAMP 和 MultiArith 的 train 数据，以最终答案是否正确作为奖励，执行 REINFORCE，再按各轮矩阵内最低权重剪除指定比例的候选边。数值题比较数值答案，AQuA 比较选项字母，提示词随题型调整。

```bash
python train.py --steps 3 --batch-size 2 --limit 6 --prune-rate 0.25
python train.py --datasets gsm8k aqua --limit 10 --output checkpoints/gsm8k-aqua.pt
python train.py --datasets svamp --limit 20 --output checkpoints/svamp.pt
python run.py --checkpoint checkpoints/topology.pt
python run.py --output results/run.json
```

`--datasets` 选择训练来源，默认使用四类数据。`--limit` 表示每个数据集的抽样题数，默认每类 6 题，组成 24 题样本池，按数据集轮流取题。实际训练题次为 `--steps × --batch-size`，超过样本池大小时循环使用。随机种子控制样本选择。原有 `--data data/gsm8k/train.jsonl` 单文件方式继续可用，与 `--datasets` 互斥。

数据目录同时提供训练与评测文件。GSM8K 和 AQuA 沿用官方划分，AQuA 还提供 validation。SVAMP 和 MultiArith 使用固定种子 0、按相同题目分组的 80%/20% 本地实验划分。训练入口检查 split 和数据指纹，拒绝 test、validation 文件。各数据集的来源、规模和划分说明见 [数据说明](data/README.md)。

```bash
python prepare_data.py
python train.py --datasets gsm8k aqua svamp multiarith --plan
```

`prepare_data.py` 下载缺失的数据并保存来源 URL、原文件与输出文件的 SHA-256。已经准备好的数据只进行本地校验。

可额外导入 **APTBench**。准备完成后，打开 **训练与评测 → 测试集评测**，勾选所需套件并设置题数。APTBench 的四个套件只用于评测。 [APTBench 数据说明](data/README.md#aptbench)

```bash
python prepare_data.py --datasets aptbench_swe aptbench_dr aptbench_tool aptbench_math
```

剪枝数量为每张矩阵有效边数乘 `--prune-rate` 后向下取整，剪除边的权重为 0，后续训练不会重新启用。检查点保存参数、配置、数据指纹、抽样清单、提示词来源、逐步运行记录和模型用量。每步更新后保存，模型调用失败时保留之前成功更新的权重。`--output` 指定新路径以开展独立实验。

默认使用固定模拟回答，模拟运行只验证流程，无法衡量模型准确率或剪枝收益。`--sparsity` 控制概率矩阵核范数与汇总权重均值的惩罚项。可用 `--sparsity 0` 单独研究策略梯度。

平台在测试集评测前，将默认系统提示词、few-shot 示例和自定义角色文本与所选数据集的完整测试集比较。发现提示词含有测试题干时会阻止启动，并显示节点或角色和样本 ID。匹配会归一化大小写、Unicode 和空白字符。通信消息统一传入可见回答原文。汇总输入边也参与学习，训练目标采用概率矩阵正则化。节点和边都在同一次训练后剪枝，论文另设剪节点后重新训练边权的阶段。

真实解题和任务驱动训练需要大模型 API。将 `.env.example` 复制为 `.env`，填写 `DEEPSEEK_API_KEY` 和账户可用的 `DEEPSEEK_MODEL`，再显式启用真实请求。已有环境变量优先于 `.env`。

```bash
python run.py --deepseek --plan
python run.py --deepseek --task "What is 3 + 2?"
python train.py --deepseek --steps 3 --batch-size 2 --limit 6 --plan
```

`--plan` 仅显示规模，不创建模型客户端。默认团队每题评测最多 9 次模型调用。训练每题执行两张图，默认训练的模型调用上限为 108 次，实际会随候选图变化。训练和平台评测遇到请求超时或连接中断时，原节点最多重试一次，含重试的真实请求上限见 `real_api_attempt_limit`。可在训练与评测页面关闭对应的重试选项。命令行训练可用 `train.py --no-retry-transient` 关闭重试。模型找不到、认证失败、限流等错误会直接显示原因。平台评测会记录超时或连接错误的失败题目，并继续处理其余样本。对比准确率只统计两组均成功作答的题目，并单列计分数与已处理数。单次请求超时默认 60 秒，可在平台的「智能体与模型 → 生成参数与请求超时」或命令行 `--timeout` 中设置。真实 Token 用量来自提供方，部分请求用量缺失时仅报告已知用量。

按智能体分别配置 API 时，编辑 `configs/agents.json`。默认映射为 `agent_1` 数学求解、`agent_2` 数学分析、`agent_3` 编程专家、`agent_4` 检查员、`final` 最终汇总者。每个节点分别创建模型客户端，可以使用不同的模型、服务地址和密钥。

每个节点可填写 `backend`、`base_url`、`model_env`、`api_key_env`、`temperature`、`max_tokens` 和 `timeout`。`backend` 支持 `deepseek`、`openai` 和 `mock`，其中 `openai` 使用 OpenAI 兼容协议。`base_url` 填写服务提供方的 API 根地址。生成参数为 `null` 时采用提供方默认值。

`model_env` 和 `api_key_env` 填环境变量名称，实际模型名称和密钥填写到本地 `.env`，各节点字段见 `.env.example`。例如 `AGENT_1_MODEL` 和 `AGENT_1_API_KEY` 对应第一个智能体。模型名称也可以在 JSON 中通过 `model` 直接填写，此时删除同节点的 `model_env`。多个节点可以引用同一个密钥变量名以复用账户。

```bash
python run.py --api-config configs/agents.json --plan
python run.py --api-config configs/agents.json --allow-real-api
python train.py --api-config configs/agents.json --allow-real-api --output checkpoints/per-agent.pt
```

配置文件须覆盖当前团队的全部节点，扩展智能体数量时同步添加对应的 `agent_5` 等条目，并保留 `final`。使用配置文件时，将模型生成参数填在文件内。`--plan` 可在尚未填写密钥时校验结构并显示按节点计算的调用预算。实际请求通过 `--allow-real-api` 启用，已有 `--deepseek` 方式继续可用。

运行记录和训练检查点按节点保存模型参数、服务地址及配置文件指纹。密钥值留在环境变量中。混合模拟和真实模型的训练标记为 `mixed_backend_diagnostic`。

核心代码位于 `ad_l/`，运行入口为 `run.py`，训练入口为 `train.py`。所有测试脚本独立放在 `tests/`，可以整目录删除。

```bash
python -m unittest discover -s tests -v
```
