# Wyckoff A-Share Analyzer

基于 **Wyckoff 方法**的 A 股结构分析工具。通过 10 步自动化分析流水线，识别股票所处的 Wyckoff 阶段（吸筹/派发/趋势延续），生成结构化分析报告和交互式 K 线图表。

## 功能特性

- **10 步分析流水线** — 周线分析 → 趋势判定 → 环境过滤 → 交易区间 → Wyckoff 事件 → 阶段识别 → 因果估算 → 目标价位 → 失效规则 → L1 特征
- **智能环境门控** — 自动识别趋势市/震荡市/高波动噪音市，跳过不适用的分析路径
- **Wyckoff 事件检测** — SC(恐慌抛售)、AR(自动反弹)、Spring(弹簧)、SOS(强势信号)、LPS(最后支撑点) 等
- **阶段识别** — 吸筹(Accumulation)、派发(Distribution)、再吸筹(Re-accumulation)、趋势延续等
- **价格目标估算** — 基于 Cause-Effect 原理的目标价位计算
- **LLM 增强推理** — 可选接入 Claude API，生成自然语言分析叙事
- **双数据源容灾** — Ashare(新浪/腾讯，免费无限) + AShareHub(API Key，备用)
- **交互式图表** — Plotly K 线图 + 交易区间标注 + 事件标记

## 截图

> 启动后在浏览器中打开 `http://localhost:8501`，输入股票代码即可查看分析结果。

## 快速开始

### 前置条件

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) 包管理器（推荐）或 pip

### 安装

```bash
# 克隆仓库
git clone https://github.com/your-username/wyckoff-a-share.git
cd wyckoff-a-share

# 创建虚拟环境并安装依赖（推荐 uv）
uv venv
uv pip install -r requirements.txt

# 或使用 pip
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

### 配置

**数据源（必需）**

默认使用 Ashare（新浪/腾讯）免费数据源，无需配置。如需 AShareHub 作为备用数据源：

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env，填入你的 API Key
ASHAREHUB_API_KEY=your_api_key_here
```

**LLM 推理（可选）**

在应用侧边栏中配置 Anthropic API Key，即可启用 L4 级别的自然语言分析。配置会自动保存到 `llm_config.json`（已 gitignore）。

### 运行

```bash
# 使用 uv
uv run streamlit run app.py --server.port 8501

# 或直接使用 .venv
.venv\Scripts\streamlit.exe run app.py --server.port 8501
```

打开浏览器访问 `http://localhost:8501`。

## 架构

```
数据层 (data/)           → 数据源协议 + 故障转移
引擎流水线 (engine/)     → 10 步分析：周线 → 趋势 → 环境门控 → 交易区间 → 事件 → 阶段 → 因果 → 效应 → 失效 → L1特征
分析层 (analysis/)       → L2 上下文 → L3 报告文档 → L4 LLM 推理（可选）
展示层 (charts/ + app)   → Plotly K 线图 + Streamlit 仪表盘
```

### 关键文件

| 文件 | 说明 |
|------|------|
| `app.py` | Streamlit 入口 |
| `engine/workflow.py` | 流水线编排器 |
| `engine/steps/` | 各步骤实现 |
| `engine/types.py` | 数据类型定义（42 种） |
| `analysis/interpreter.py` | 叙事生成 + 上下文文档 |
| `analysis/llm.py` | Claude API 推理 |
| `data/provider.py` | 数据源协议 + 注册 + 容灾 |
| `charts/plot.py` | Plotly 图表构建 |

## 技术栈

- **Streamlit** — Web 界面
- **Plotly** — 交互式图表
- **Pandas / NumPy** — 数据处理
- **Ashare** — A 股数据获取（新浪/腾讯）
- **AShareHub** — 备用数据源 SDK
- **Anthropic SDK** — Claude API 推理（可选）

## 开发

```bash
# 运行 E2E 测试
uv run python test_e2e.py
```

项目使用 `pathlib.Path(__file__)` 相对路径解析，无硬编码绝对路径。引擎步骤是纯函数：输入数据类 → 输出数据类，无副作用。

### 代码索引（可选）

本项目支持使用 [Graphify](https://github.com/wishworldbetter/seedex-skills) 生成代码知识图谱，便于理解架构和代码关系。安装后运行：

```bash
graphify .
```

生成的知识图谱（`graphify-out/`）不会提交到仓库，需自行索引。

## 许可证

[MIT License](LICENSE)

## 免责声明

本工具仅供学习和研究用途，不构成任何投资建议。股市有风险，投资需谨慎。使用本工具进行任何投资决策所产生的后果由用户自行承担。
