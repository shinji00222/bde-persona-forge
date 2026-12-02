# bde-persona-forge

通用的 AI 个人数字孪生语料清洗与构建流水线。

核心目标不是堆砌固定台词（静态 Few-shot），而是为**三层认知架构**准备干净、带时间戳、无数据泄漏的结构化资产：

1. **常驻核心认知层（BDES）**：Background（含母语与知识边界）/ Decision Procedure / Evaluation / Style（说话风格、语癖、原声短句锚点与去 AI 腔规则）。
2. **混合 RAG 情景记忆层**：独立情景记忆卡片，强制携带真实发生时间（`eventDate`）与逐字本人原话（`evidence`，代码级子串硬校验防幻觉）；`topic` 与立场摘要按人物母语（`native_language`）统一输出，`evidence` 严格保留原话语言。
3. **无梯度学习与校准闭环**：按事件/场次物理隔离的 `train` 练习集与 `holdout` 盲测集（按母语第二人称生成，含知识边界拒答负样本），防止 RAG 照抄泄漏。

## 数据资产隔离

本仓库**只包含通用引擎代码与配置模板**，不包含任何具体人物的语料或产物：
- `data/`、`outputs/`、`.env`、`*.jsonl`、`*.parquet`、`*.csv` 已全部加入 `.gitignore`；
- `personas/*` 默认忽略，仓库仅保留通用模板 `personas/_template/persona.yaml`。

## 安装方式（核心与多模态可分开装）

只洗文本/字幕/JSONL，装核心版就行，不带显卡和音频依赖：

```powershell
pip install -e .
```

如果需要直接吃音视频或 B 站/播客链接（本地 0 Token 跑 FunASR 语音转写 + CAM++ 声纹分离），再按需加装 `[media]` 和系统 `ffmpeg`（可以装在本机，也可以单独装在 WSL 显卡环境里用 `--runtime wsl` 调用）：

```bash
pip install -e ".[media]"
```

## 快速开始

```powershell
# 1. 复制模板创建你自己的本地人物配方
Copy-Item -Recurse personas/_template personas/my-persona

# 2. 配置 DeepSeek（或任意 OpenAI 兼容）API Key
Copy-Item .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY
```

运行完整流水线（CLI 或图形界面二选一）：

```powershell
$env:PYTHONPATH = "src;.venv\Lib\site-packages"

# 方式一：启动本地图形界面工作台（http://127.0.0.1:8765）
python -m bde_persona_forge ui

# 方式二：CLI 分步执行
# （可选）先把 media_sources.yaml 里的音视频/字幕转成带说话人隔离的 media.jsonl（0 Token）
python -m bde_persona_forge ingest-media --persona my-persona

# 拉取与确定性双轨清洗（主语料 + micro_reactions 微反应池）
python -m bde_persona_forge fetch --persona my-persona
python -m bde_persona_forge clean --persona my-persona
python -m bde_persona_forge split --persona my-persona

# 调 DeepSeek API 三路抽取（建议先加 --max-docs 3 小批量试跑）
python -m bde_persona_forge extract --persona my-persona --max-docs 3

# 导出 BDES System Prompt、Markdown 情景记忆（可直接同步给 dsh-persona-continuity）与评测集
python -m bde_persona_forge export --persona my-persona

# 多角色批量执行，并汇总到同一个父目录供 dsh-persona-twin 一键「批量挂载父目录」
python -m bde_persona_forge batch-run --all --stages ingest-media,fetch,clean,split
python -m bde_persona_forge bundle-dsh --all --out outputs/dsh-batch
```

## 项目结构

- `src/bde_persona_forge/cli.py` 提供命令行入口，`web/` 提供本地网页和 HTTP 接口。
- `adapters/` 接入各类语料源。`pipeline/workflow.py` 提供两个入口共用的拉取、清洗和切分流程，`pipeline/media_ingest.py` 与 `pipeline/wsl_asr_worker.py` 负责可选的 0 Token 音视频预处理，`pipeline/batch.py` 负责多角色批跑与导出打包，`pipeline/extract.py` 和 `pipeline/export.py` 负责抽取与导出。
- `personas/_template/` 提供人物与媒体清单配置模板（`persona.yaml`、`media_sources.yaml`）。本地 `data/<persona>/` 的阶段目录按处理顺序编号，导出结果在 `05-exports/`。
- `tests/` 覆盖流水线、多模态预处理、批处理打包和本地 Web 接口一致性。

## 运行测试

```powershell
$env:PYTHONPATH = "src;.venv\Lib\site-packages"
python -m pytest -v
```
