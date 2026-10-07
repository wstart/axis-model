# Axis Model

在 Apple Silicon 上跑本地大模型，给 Claude Code 和 dsh 当后端。

自建 MLX 推理服务 + macOS 菜单栏管理应用。核心是把「本地模型太慢没法用」
变成「可以日常用」——通过前缀缓存复用，把 Claude Code 那三万 token 的
系统提示从每次重算变成一次建好长期复用。

```
Claude Code ──/v1/messages──┐
                            ├──> MLX 推理服务 ──> 本地模型
dsh ────/chat/completions───┘         ▲
                                      │
                        Axis Model.app（菜单栏）
```

## 实测数据

在 M3 Max 128GB 上，模型 Qwen3.6-35B-A3B-8bit（MoE 激活 3B）：

| 场景 | 优化前 | 优化后 |
|---|---|---|
| 同一目录换问题 | 200 秒 | **0.7–3.5 秒** |
| 多轮对话第 5 轮 | 越来越慢 | **0.8 秒**（缓存命中 98.6%） |
| 全新项目首次 | 226 秒 | **41 秒** |
| 服务重启后首次 | 200 秒 | **秒级**（缓存存盘恢复） |
| 生成速度 | 15 tok/s (dense 27B) | **44.8 tok/s** (MoE 激活 3B) |

## 为什么需要前缀缓存

Claude Code 每次请求都带着约 3 万 token 的系统提示（工具定义、skills、
CLAUDE.md）。本地模型 prefill 速度约 175 tok/s，算下来每次要等三分钟。

缓存住这段前缀，后续请求只处理新增的几十个 token，就从三分钟变成一秒。

难点在于 Qwen3.5/3.8 是混合注意力架构，其中 `ArraysCache` 层的
`is_trimmable()` 为 False——线性注意力的递推状态在数学上无法回退到任意
位置。所以标准的「裁剪 KV cache」做法在这里行不通，改用快照与恢复：
prefill 到稳定前缀处拍快照，生成结束后恢复，让缓存始终停在
「系统提示 + 历史对话」的位置，不被本轮提问污染。

## 功能

**推理服务**（`mlx_server/`）
- Anthropic Messages API + OpenAI/DeepSeek 兼容端点，两种客户端共用一套缓存
- 前缀缓存：16 槽按内容匹配、LRU 淘汰保护高价值槽、退出存盘启动恢复
- base 预热：把各项目系统提示的公共前缀预热成基线，新项目首次直接接上
- 采样参数运行时可调，思考模式可开关
- 完整请求上下文留存，可查看客户端实际发了什么、模型实际收到什么

**菜单栏应用**（`QwenToggle/`，打包为 `Axis Model.app`）
- 服务启停、模型一键切换（不重启服务）；也可指定任意目录加载，模型不必放在扫描目录内
- 图标按状态变色：绿=运行中、橙=启动/停止中、黄=待命（服务在但没模型）、灰=已停止；
  服务就绪、停止、意外中断时发系统通知，不用盯着菜单栏
- 装进 `/Applications`，首次启动自动加入登录项（面板里可关）
- TPM/RPM、缓存命中率、槽位占用、内存实时显示
- 粘贴 hf-mirror / ModelScope 模型链接即可下载（aria2c 多线程，支持断点续传；
  大文件自动走 ModelScope 国内 CDN，见「下载器」）
- 请求上下文查看器、运行日志

## 安装

```bash
git clone https://github.com/wstart/axis-model && cd axis-model
./install.sh
```

脚本会检查环境、装依赖（mlx-lm / aria2）、编译菜单栏应用并装进
`/Applications`、配置开机自启的推理服务并启动。**安装过程不下载模型**：
没有本地模型时服务以待命模式启动（菜单栏图标黄色），装好后点开
「模型库」粘贴 hf-mirror 链接下载，或用「从目录加载」指向已有模型
（64GB+ 推荐 8bit 约 37GB，否则 4bit 约 20GB）。已有服务在跑的话沿用它
正在用的模型和解释器。

要求：macOS 14+、Apple Silicon、Python 3.10+、Swift 5.9+（Xcode 命令行工具）。

卸载：

```bash
./uninstall.sh            # 保留模型文件
./uninstall.sh --purge    # 连模型一起删
```

卸载会停服务、删 LaunchAgent、移除 `/Applications/Axis Model.app` 及其登录项。

更新：菜单栏应用每 6 小时 `git fetch` 一次，落后 `origin/main` 时发系统通知，
面板顶部出现「有新版本 · 落后 N 个提交」和「更新」按钮；点一下就拉代码、
重编译应用、重启服务（缓存先存盘）并重启应用。等价于手工跑：

```bash
./update.sh
```

不会在你不知情时重启服务——更新时机始终由你点击决定。

<details>
<summary>手动部署（不用脚本）</summary>

```bash
pip install mlx-lm && brew install aria2
cd QwenToggle && ./build.sh /Applications && open "/Applications/Axis Model.app" && cd ..
# 应用要知道服务代码在哪（无 launchd 时的兜底启动）：
defaults write local.axismodel serverDir -string "$PWD/mlx_server"

cd mlx_server
python3 server.py --model /path/to/mlx-model --port 1234 \
  --cache-dir ~/Library/Caches/AxisModel/prompt-cache \
  --model-root ~/Desktop/model
```

想开机自启就把 `deploy/com.local.mlxserver.plist` 里的 `YOUR_USERNAME`
和模型路径改掉，放进 `~/Library/LaunchAgents/` 后 `launchctl load`。
注意 Python 要填真实解释器路径，pyenv 的 shim 在 launchd 环境下会失败。

</details>

## 使用

模型对外固定别名 `axis_model`，换模型不必改客户端配置：

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:1234
export ANTHROPIC_AUTH_TOKEN=dummy
export ANTHROPIC_MODEL=axis_model
claude
```

dsh 见 `deploy/dsh/README.md`。

## 选模型

Apple Silicon 的瓶颈是内存带宽，每步只读激活参数，所以 **MoE 远快于
同尺寸 dense**：

| 模型 | 架构 | 体积 | 生成速度 |
|---|---|---|---|
| Qwen3.8-27B-oQ4 | dense 27B | 16.6 GB | 15 tok/s |
| Qwen3.6-35B-A3B-8bit | MoE 激活 3B | 36.8 GB | **44.8 tok/s** |

体积大一倍多，速度快 3 倍。所以别为了省内存选 dense，也别为了那点速度
牺牲量化精度——8bit 比 4bit 在代码任务上强不少（HumanEval 相差约
5.5 个点），而 MoE 的 8bit 依然比 dense 的 4bit 快。

已有 bf16 权重的话，本地量化比重新下载快得多：

```python
from mlx_lm import convert
convert(hf_path="path/to/bf16", mlx_path="path/to/8bit", quantize=True, q_bits=8)
```
实测 67 GB bf16 转 8bit 只要 48 秒。

## 接口

```
POST /v1/messages          Anthropic 协议（支持 stream）
POST /chat/completions     OpenAI/DeepSeek 协议（dsh 用，支持 stream）
GET  /stats                TPM/RPM、缓存命中率、内存
GET  /contexts             最近请求；/contexts/<id> 取完整上下文
GET|POST /config           采样参数
GET  /models/available     可切换模型；POST /model/switch 切换
POST /model/inspect        检查任意目录能否作为 MLX 模型加载
POST /hub/resolve          解析粘贴的链接/仓库名，返回体积等信息
POST /hub/download         下载；/hub/status 查进度；/hub/stop 停止
POST /cache/save           前缀缓存存盘
```

## 已知限制

- MTP 推测解码接好了但用不了：mlx-lm 尚未实现 `qwen3_5_mtp` 架构，
  加载失败会自动退回普通解码
- 换工作目录会因系统提示里的 memory 路径变化导致前缀断开，需另占一槽
  （这正是槽位设 16 的原因）
- 不做站内搜索：hf-mirror 对 `/api/*` 只回 308 重定向、并不真正承载查询。
  改为在镜像站上自行搜索，把链接粘贴进「模型库」窗口即可下载

## 下载器

`mlx_server/hfgrab.py` 源自 [wstart/hfgrab](https://github.com/wstart/hfgrab)，
以本仓库的版本为准。服务端的 `hub.py` 只做封装：仓库标识解析、体积查询、
落盘量统计都直接 `import hfgrab` 复用，下载本身以子进程跑 hfgrab（便于随时
终止，卡死自愈也由它负责）。

下载源：HuggingFace 已把文件迁到 Xet 存储，hf-mirror 对大文件只转发到美国
CDN、并不承载，国内直连不通、走代理也慢。所以每个大文件先查 ModelScope 上的
同名仓库，sha256 与 HuggingFace 一致就从 ModelScope 国内 CDN 下，其余（没有
sha256 可核对的小文件、ModelScope 上没有或对不上的）照旧走 hf-mirror。
HuggingFace 元数据查不到（如未开代理）时，整仓按 ModelScope 的文件清单下载。

## 许可

MIT
