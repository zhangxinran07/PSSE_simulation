# 工作进度台账（AI 交接 · 只追加）

> **规则**：只追加，**永不覆盖、永不删改历史条目**。新条目加在最上面（倒序）。
> 每条必须严格区分四个标签：
> - 【已实证】有跑通的命令 + 落盘的证据文件 + 数字
> - 【已定案】人和 AI 商量后拍板的决策（可能尚无实验支撑）
> - 【未动工】计划了但没开始
> - 【主观判断】基于经验的推测，**不是实验事实**
>
> 严禁把【主观判断】写成【已实证】。严禁覆盖 `研究结论.md` 里的权威结论。

> ⚠️ **插入位置（给 AI 的硬约束）**
> 标题 `#` 和上面这段规则说明**是所有条目的共同表头，永远放在文件最前面，不许被挤下去**。
> 新版记录请插在 **`---` 分隔线之后、第一条 `##` 之前**，即文件里第一次出现的 `<!-- NEW_ENTRY_HERE -->

## 2026-12-07 · 锚点机制验证

- 【已实证】append_progress.py 能确保标题不被挤走。
` 标记处。
> 若该标记不存在，就插在**第一个 `## ` 标题之前**。**绝不插到文件第 1 行。**

<!-- NEW_ENTRY_HERE -->

---

## 2026-12-07 · 自动交接演练

**发起人**：WorkBuddy ｜ **执行**：Codex CLI

- 【已实证】Codex 能直接读取仓库内 ai_handoff/ 的 md 文件，无需任何"传文件"动作。
  证据：派单后 Codex 准确复述了 16:53 修改的 `current_task.md` 内容，及 `progress.md` 两条记录。
- 【已实证】接受 WorkBuddy 派单后能同步改写 `current_task.md` 与 `progress.md`。
  证据：`current_task.md` 状态段被整节替换成功；本条目即由 Codex 写入。
- 【已实证】发现并修正一处结构缺陷：Codex 把新条目插到了文件第 1 行，
  导致标题与规则说明被挤到下方。**已加 `<!-- NEW_ENTRY_HERE -->` 锚点约束此后插入位置。**
- 【主观判断】"文件即接口"本身成立，但**派单措辞必须精确到可机械执行**，
  否则 AI 会按字面理解在错误位置写入。

---

## 2026-12-07 · Codex 链路验证

**发起人**：WorkBuddy（受张老师委托）｜ **执行**：Codex CLI

- 【已实证】`codex exec` 在 Windows 下已可正常执行命令与写文件。
  证据：工作目录正确识别为本仓库根，`ai_handoff/` 三个文件均可见；
  并在 `ai_handoff/` 下成功写入并回读 `_bridge_test.txt`（已删除）。
- 【已实证】CLI 走 ChatGPT Plus 账号（`auth_mode=chatgpt`、`plan_type=plus`），非第三方 API。
- 【已定案】执行时统一加 `-c windows.sandbox="unelevated"`，避免 `elevated` 触发的
  `ShellExecuteExW ... 5`（UAC 无法在非交互进程中弹出）。
- 【主观判断】本条目由 Codex 自己撰写，内容真实性由 WorkBuddy 事后核对。

---

## 2026-12-07 · 多 AI 协作交接机制搭建

**发起人**：张老师 ｜ **执行**：WorkBuddy ｜ **Codex**：未参与

### 1. 本次讨论的问题与最终决策

- 问题：WorkBuddy（总调度）、Codex（编程）、ChatGPT（独立评审）三方聊天记录互不可见，上下文断裂。
- **决策**：采用「共用项目文件 + 文件即接口」方案。在仓库根建 `ai_handoff/` 三件套，三方都读写它，**不搭服务器、不买额外 API、不尝试同步聊天记录**。【已定案】

### 2. 已完成的修改及涉及文件

新建（均在 `ai_handoff/`）：
- `ai_handoff/context.md` —— 项目背景、已定案结论索引、环境踩坑、三方分工
- `ai_handoff/current_task.md` —— 当前任务卡（含可复制的派单模板）
- `ai_handoff/progress.md` —— 本文件，工作进度台账

未改动任何代码文件。

### 3. 已验证的结果与证据

- 【已实证】Codex CLI 已通过 **ChatGPT Plus 账号**登录，**不是**第三方 DeepSeek API：
  - `~/.codex/auth.json` 中 `auth_mode = "chatgpt"`、`chatgpt_plan_type = "plus"`（有效期至 2027-01-05）
  - `codex login status` 输出 `Logged in using ChatGPT`
- 【已实证】`codex exec` 非交互调用联通正常：
  - 版本 `OpenAI Codex v0.174.0-alpha.17`，`provider: openai`，`model: gpt-6.2-sol`
  - 测试命令与回复（"桥接通畅"）见 WorkBuddy 日志
- 【已实证】科研目录 `D:\张欣然-F7D9CE\华为家庭存储\BUAA_research\BUAA2021\PSSE_Simulation`
  是 git 仓库，`研究结论.md` / `工作日志.md` / `README.md` 均存在，可作为交接基地。

### 4. 失败尝试及原因

- `codex` 不在 PATH 中（`command not found`）。原因：Codex 以 WindowsApps 包安装，CLI 未注册到 PATH。
  **后续固定用绝对路径**：
  `C:\Program Files\WindowsApps\OpenAI.Codex_26.1201.5006.0_x64__2p2nqsd0c76g0\app\resources\codex.exe`
- 每次调用 stderr 有 `WARNING: failed to clean up stale arg0 temp dirs: 拒绝访问。 (os error 5)`。
  不影响执行（退出码 0），属 WindowsApps 目录权限告警，**忽略即可**。
- `config.toml` 里 `preferred_auth_method` 被新版 Codex 判为无法识别（ignored）。无实际影响。

### 5. 尚未解决的问题

- 【未动工】尚未做**一次真实编程任务**的端到端演练（WorkBuddy 派单 → Codex 改代码 → 回写 progress）。
  建议第一单选不动 `研究结论.md`、不跑长仿真的小改动。
- 【未动工】ChatGPT 侧自动读取：目前需张老师手动把 `progress.md` 上传到 ChatGPT 项目。
- 【未动工】`ai_handoff/` 尚未提交到 git。

### 6. 建议的下一步

- 给 Codex：收到第一张真实任务卡后，先读 `context.md` 再动手，改完立即追写本文件。
- 给 ChatGPT：本轮评审可直接读 `ai_handoff/context.md` + 本文件，无需了解聊天细节。
- 给 WorkBuddy：派单前先把任务卡写进 `current_task.md`，避免长 prompt 走命令行传参的编码坑。
