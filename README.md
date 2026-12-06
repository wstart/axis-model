# Axis Model

在 Apple Silicon 上跑本地大模型，给 Claude Code、dsh 和其他 OpenAI 兼容客户端
当后端；浏览器打开 `http://127.0.0.1:1234` 就是 Axis 的智能体网页界面（基于 DeepSeek
Harness，即 dsh，换成 Axis 品牌、只用本机模型）。

推理引擎默认用 [splash](https://github.com/incoai/splash)（DFlash2 推测解码 + 专用
Metal 内核 + 前缀缓存），并可选接入 [Strata](https://github.com/Niko1221/Strata)
作为第二引擎（`splash` 优先；遇到 `Qwen3.8-Flash-Next` 的超内存 SSD 专家流式加载、
Gyro 量化、已有 `strata-*.json` 配置或未装 `splash` 的 Apple Silicon / macOS 15+
机器时自动或手动走 `Strata`）。外面一层服务负责固定端口与模型名、模型下载与双引擎切换、
采样默认值、统计与请求上下文留存，并自带一份 [dsh](https://github.com/deepseek-ai/deepseek-harness)
作网页界面，再加一个 macOS 菜单栏管理应用。客户端配置永远不用改：端口、
`axis_model` 别名、dsh 用的路径都固定。

```
Claude Code ───/v1/messages──────────┐
dsh 命令行 ────/chat/completions─────┤
OpenAI 客户端 ─/v1/responses 等──────┼──> Axis 服务 :1234 ──转发──> splash / strata :1235 ──> 本地模型
浏览器 ────网页、/api、WebSocket─────┘    （管理 / 统计）           （推理 / 缓存）
                                          │          ▲
                       模型接口以外的路径  ▼          │ /v1/messages
                                   网页界面 dsh :1236 ┘
                                                 ▲
                                    Axis Model.app（菜单栏）
```

日志与记录都在 `~/.axis_log`（见「网页界面」）。

## 实测数据

在 M3 Max 128GB 上，模型 Qwen3.6-35B-A3B-8bit（MoE 激活 3B）。以下为当时旧版
mlx-lm + 自研前缀缓存（5483235）与 splash 1.4.0 的实测对照：

| 场景 | 旧版 mlx-lm | splash |
|---|---|---|
| 解码速度（短 prompt） | 58 tok/s | **194 tok/s** |
| 解码速度（Claude Code 实际请求，1.4 万 token 上下文） | ~50 tok/s | **135–159 tok/s** |
| Claude Code 小编码任务（读文件→加函数→写测试），冷启动 | 39.2 秒 | **19.6 秒** |
| 同一任务再跑一次（新会话、相同 prompt） | 31.5 秒 | **7.6 秒** |
| 同一段 7.7K token 系统提示换个问题，首 token | 6.2 秒 | **0.07 秒** |
| 冷启动 1.5 万 token 系统提示 | 13.1 秒 | **10.8 秒** |
| 新项目首次请求（与老项目共享部分系统提示） | **3.4 秒** | 12.0 秒 |
| 回放基准 `bench/` holdout（15 步，每步只输出 30–80 token） | **37.5 秒** | 42.0 秒 |

回放基准每步输出极短，体现不出解码速度，反而放大了新项目首次的劣势
（原因见下节）。实际用 Claude Code 时一次回复常有几百上千 token，上面那个编码任务
快 2–4 倍（4 倍那次是相同 prompt、几乎整段命中的最好情况）。27B 的数据见「选模型」。

升级到 splash 1.7.7 后新增 `Qwen4-35B-A3B` 家族：在 M3 Max 128 GB 上实测
`Qwen4-35B-A3B-Uncensored AD-Q5_K_M` 实占约 28.6 GB 内存，原生 1M 上下文，解码
**146–217 tok/s**。

## 为什么换成 splash

Apple Silicon 上解码的瓶颈是内存带宽：每生成一个 token 都要把激活的权重读一遍。
splash 给每个模型家族配了一个专门训练的 DFlash2 草稿模型（1–4 GB），一次猜
7 个 token、主模型一次前向校验完，猜中的直接采用。输出分布与主模型单独生成
完全一致，但每次前向能产出多个 token。

前缀缓存也交给 splash：Claude Code 每次请求都带着约 3 万 token 的系统提示，
缓存住它，后续请求只算新增部分。Qwen3.5/3.6/3.8 是混合注意力，线性注意力的
递推状态无法回退到任意位置，只能从存过状态的地方接着算。splash 在每轮对话
结尾、以及长预填途中每 4096 token 存状态，并能落盘、重启后接上。

取舍：splash 途中的检查点是滚动的，只保留最后一个，换个项目时本该共享的工具
定义段（约 3 万 token，所有项目都一样）接不上。所以转发层在一组新工具第一次出现时
并发发一个只含工具定义的极短请求，让 splash 在工具段末尾留下复用点：之后新项目、
新会话的首个请求只算项目相关的部分（27B 实测约 47 秒 → 20 秒），第一个请求本身
不变慢。

## 功能

**推理服务**（`mlx_server/`）
- 推理由 splash（优先）或可选 Strata 子进程完成，随服务启停；Anthropic Messages、
  OpenAI Chat Completions、OpenAI Responses 三种协议共用服务端，splash 前缀缓存
  落盘、重启后接上
- 网页界面也在 :1234 上：浏览器打开 `http://127.0.0.1:1234` 就是 dsh（智能体对话、
  工具调用、读写文件、会话历史），Axis 品牌，只用本机模型，不接任何外部大模型 API；
  「设置 → MCP 服务器」里可视化管理 MCP 服务器；自带固定版本的 Node 与 dsh，不依赖机器上
  原有的 dsh（见「网页界面」）
- 任何 model 名都接受（Claude Code 后台任务会用 haiku 之类的名字），统一路由到当前模型
- 支持 MLX 与 GGUF 两种格式；GGUF 仓库里有多个量化版本时只下选中的那个
- 模型切换不重启服务，切换失败自动回到原来的模型；按模型自动调度或手动指定引擎
  （`auto` / `splash` / `strata`）；使用 splash 缺配套草稿模型时自动下载，下完自动加载；
  记住上次加载的模型与引擎，重启后接着用（命令行 `--model` / `--engine` 改了以命令行为准）
- 先监听端口、再在后台加载模型，加载期间 `/health` 回 `loading`；推理引擎出故障
  自动恢复（引擎进程退出或停止重启时重新加载，10 分钟内最多 3 次）
- 一组新工具第一次出现时并发预热工具定义段，换项目、开新会话时首个请求少算一大段
- 能看图的模型（GGUF 带 `mmproj`）支持图片与 PDF；纯文本模型收到图片时换成文字
  占位，会话不会从此每轮报错
- 采样参数运行时可调，思考模式可开关（客户端没指定时以面板为准）
- 完整请求上下文留存，可查看客户端实际发了什么、模型回了什么
- 只接受本机访问，挡住浏览器里的跨站请求（见「安全」）

**菜单栏应用**（`QwenToggle/`，打包为 `Axis Model.app`）
- 服务启停、模型一键切换（不重启服务）；也可指定任意目录加载，模型不必放在扫描目录内
- 图标按状态变色：绿=运行中、橙=启动/停止中、黄=待命（服务在但没模型）、灰=已停止；
  服务就绪、停止、意外中断时发系统通知，不用盯着菜单栏
- 装进 `/Applications`，首次启动自动加入登录项（设置里可关）
- 生成速度、首字延迟、累计缓存命中率、内存实时显示；处理长请求时显示预填进度和
  预计剩余时间；机器过热、内存吃紧时提示
- 启动中、切换中、等草稿下载等状态都有显示，切换结果和失败原因留在面板上
- 模型列表标出当前模型、格式（MLX/GGUF）、能否看图，不能加载的置灰并写明原因
- 粘贴 hf-mirror / ModelScope 模型链接即可下载（aria2c 多线程，支持断点续传；
  大文件自动走 ModelScope 国内 CDN，见「下载器」）；GGUF 仓库可选其中一个版本
- 请求上下文查看器、运行日志；「网页」按钮带着登录令牌打开网页界面；面板右上角「接入配置」
  复制 Claude Code 与 OpenAI 兼容客户端接入本服务的配置

## 安装

```bash
git clone https://github.com/wstart/axis-model && cd axis-model
./install.sh
```

脚本会检查环境、装依赖（splash / aria2，以及网页界面用的 Node 与 dsh：
`install-dsh.sh` 装进 Axis 自己的目录，约 1 GB、2–3 分钟，走 npmmirror 国内镜像）、
编译菜单栏应用并装进 `/Applications`、配置开机自启的推理服务并启动，最多等
10 分钟到服务就绪（待命时打印原因）。dsh 没装上（比如断网）不影响模型接口，
网络恢复后重跑 `./install.sh` 即可。**安装过程不下载模型**：没有本地模型时服务以待命模式
启动（菜单栏图标黄色），装好后点开「模型库」粘贴 `unsloth/Qwen3.8-27B-GGUF`、
选 `UD-Q4_K_XL`（约 17.6 GB，能看图）下载，或用「从目录加载」指向已有模型。
已有服务在跑的话沿用它正在用的模型和解释器；沿用不到时优先 27B GGUF，
splash 不支持的模型会被跳过并说明原因。

要求：**M3 及以上芯片、macOS 26.4+**（splash 的 Metal 内核所需）、Homebrew、
Python 3.10+（服务只用标准库）、Swift 5.9+（Xcode 命令行工具）。

可选第二推理引擎 **Strata**（[Niko1221/Strata](https://github.com/Niko1221/Strata)）：
双引擎模式下始终 `splash` 优先，仅在遇到 `Qwen3.8-Flash-Next` 的超内存 SSD
专家流式加载、Gyro 量化、目录自带 `strata-*.json` 配置，或未装 `splash` 的
Apple Silicon（M1 及以上、macOS 15+）机器时使用 `Strata`。不需要可不装；按需运行
下面一行安装 CLI 与 Metal 引擎组件即可：

```bash
curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o /tmp/strata-install.sh && sh /tmp/strata-install.sh && strata update --yes
```

（`./install.sh` 默认会检查并安装 `splash`，因此 M1/M2 或 macOS 15+ 机器若只用
`Strata`，可跳过 `./install.sh`，直接参考下方「手动部署」运行 `server.py`。）

从旧版（mlx-lm 推理）更新过来的：应用内「更新」拉下代码后服务会进入待命，
提示未安装 splash。在仓库目录跑一次 `./install.sh` 即可（装 splash、重写服务
配置、清掉旧版留在缓存目录里的 `slot-*.safetensors`，模型与设置都沿用）。

从加网页界面之前的版本更新过来的：同样要跑一次 `./install.sh`（装 dsh、把
`~/Library/Logs/AxisModel` 里的日志与请求记录搬到 `~/.axis_log` 并删掉旧目录、重写服务
配置）。不手工跑的话，应用内「更新」第二次起会发现服务配置是旧版，自动改跑 `install.sh`。

卸载：

```bash
./uninstall.sh            # 保留模型文件，以及网页界面的配置与对话记录
./uninstall.sh --purge    # 连模型、dsh 配置与 ~/.axis_log 一起删
```

卸载会停服务、删 LaunchAgent、移除 `/Applications/Axis Model.app` 及其登录项、
删掉日志与请求上下文和装的 Node 与 dsh。

更新：菜单栏应用每 6 小时 `git fetch` 一次，落后 `origin/main` 时发系统通知，
面板顶部出现「有新版本 · 落后 N 个提交」和「更新」按钮。点一下按五步走，面板上显示
「第几步 / 共 5 步」和进度条：

1. 检查更新：拉取代码
2. 检查推理引擎 splash：没装就 `brew install incoai/tap/splash`，低于 1.7.7 就 `brew upgrade`；
   芯片或系统不满足（M3+、macOS 26.4+）则停在这里，正在跑的服务和应用照常可用
3. 检查网页界面 dsh：服务配置是加网页界面之前的旧版时，改跑 `install.sh` 重新配置
4. 重编译菜单栏应用，编完立刻换上：图标只消失一两秒，新应用接着显示后面的进度
5. 重启推理服务（缓存先存盘），等到模型加载好。这次更新没动服务端（`mlx_server/`、
   `install-dsh.sh`、推理引擎）就不重启：正在生成的请求不被打断，模型也不用重新加载

失败时面板上显示红色的原因（哪一步、为什么），带「查看日志」「重试」，并发系统通知；
完成时显示「更新完成」与结果。等价于手工跑：

```bash
./update.sh
```

不会在你不知情时重启服务——更新时机始终由你点击决定。

几处细节：

- 进度写在 `~/.axis_log/update-status`，输出在 `~/.axis_log/update.log`
- 换应用时按进程名结束所有实例：仓库编译目录、别的克隆里也有同 ID 的 `Axis Model.app`，
  从那里启动的也会退出；应用启动时也会让比它早启动的实例退出，菜单栏上始终只有一个图标
- `update.sh` 先把自身复制到临时目录再执行（`git pull` 会改写它），拉取之后换用刚拉下来的
  版本跑剩下的步骤，所以更新流程本身的修改当次就生效。加这一条之前的旧版本第一次
  更新到新版时，跑的仍是旧流程（看不到进度），之后的更新才是上面这样

<details>
<summary>手动部署（不用脚本）</summary>

```bash
brew install incoai/tap/splash aria2
cd QwenToggle && ./build.sh /Applications && open "/Applications/Axis Model.app" && cd ..
# 应用要知道服务代码在哪（无 launchd 时的兜底启动）：
defaults write local.axismodel serverDir -string "$PWD/mlx_server"

cd mlx_server
python3 server.py --model /path/to/model --port 1234 \
  --cache-dir ~/Library/Caches/AxisModel/prompt-cache \
  --model-root ~/Desktop/model \
  --engine auto   # 可选 auto（默认，splash 优先）/ splash / strata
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

自己另装的 dsh（命令行、headless）见 `deploy/dsh/README.md`；网页界面不用配置，见下节。

其他 OpenAI 兼容客户端：Base URL 填 `http://127.0.0.1:1234/v1`，模型名
`axis_model`，API Key 随便填；Chat Completions 与 Responses 两种接口都支持。

## 网页界面

点菜单栏的「网页」按钮，默认浏览器打开 `http://127.0.0.1:1234`，就是基于
[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness)（dsh）的 Axis 网页界面：
智能体对话、执行命令、读写文件、会话历史。模型只有「Axis 本地模型」（经 :1234
调当前加载的模型，菜单栏换模型后它跟着换）。

- **登录**：dsh 每次启动生成新的登录令牌。「网页」按钮带着令牌打开，浏览器换到一个
  30 天有效的 Cookie，dsh 重启后仍有效，之后直接打开 `http://127.0.0.1:1234` 即可。
  没登录过的浏览器直接打开会看到说明页，让你从菜单栏进入
- **私有安装**：`install-dsh.sh` 把固定版本的 Node（v24.22.1，按官方 SHA-256 核对）与
  dsh（0.2.1-rc.5）装进 `~/Library/Application Support/AxisModel/dsh/`；dsh 自己的配置
  （`DSH_HOME`）也在这里的 `home/`。机器上原有的 Node、dsh 和 `~/.dsh` 都不动
- **进程**：服务把 dsh 当子进程起在 :1236（对外端口 +2），模型接口以外的路径（页面、
  `/api`、WebSocket）原样转给它。dsh 崩溃会自动重启（10 分钟内启动 3 次都失败就不再重启），起不来时
  模型接口照常可用，菜单栏「网页」格子下写「未运行」，原因在 `/health` 的 `web` 与日志里。
  dsh 进程还在却不响应（比如读文件卡在 macOS 的授权弹窗上）时，服务的看门狗约半分钟内发现，
  `/health` 报 `stuck`、菜单栏「网页」格子写「无响应」，网页请求立刻回说明页；恢复响应后
  自动回到运行中。单个请求等响应头最多 2 分钟，不会一直转圈
- **重新安装**：网页界面没启用（服务配置是旧版）、没装好或反复起不来时，浏览器里那页
  说明下面有「运行 ./install.sh 重新安装」按钮，点了就在后台跑 install.sh 并显示输出，
  不用开终端。install.sh 另开会话运行，中途重启服务也不会被一起停掉
- **配置**：第一次启动时用 dsh 的 web 模板新建 profile `axis`。网页上的设置存在它的
  `cordis.patch.yml` 里，Axis 不覆盖；想恢复默认就删掉 `home/profiles/axis`，下次启动重建。
  插件页或智能体往 profile 里另装的 dsh 自带包（比如用 pnpm 装 MCP 客户端时带进来的
  dsh-tools、dsh-scope），每次启动前自动删掉：dsh 会先加载 profile 里的那份，同一模块成了
  两份，从第二个会话起新建就报 `tool "subagent" is already registered`
- **Axis 品牌**：`mlx_server/dsh-axis/` 是一个 dsh 组合包，每次启动 dsh 前复制到
  `home/axis-bundle` 再链进 profile（插件页「已安装插件」里能看到它；用副本是因为仓库常在
  桌面，macOS 对桌面有隐私保护，运行时读那里会卡在授权上）。它占 dsh 留给品牌的插槽，侧栏
  与首屏换成 Axis 的标志，页面标题与标签图标是 Axis Model，模型的系统提示词也说自己是
  Axis Model。不改 dsh 的安装文件
- **模型状态**：侧栏名字下面一行显示当前模型；读上下文时带进度与预计还要多久（按最近的
  读取速度估），生成时带已生成的 token 数；同时有几个请求（别的客户端的也算）一并标出；
  加载中、待命、连不上服务也写在这里
- **新会话首轮**：dsh 把运行环境说明与技能清单排在用户的话后面，服务转发前把它们挪到
  前面，同一工作区的新会话共用这段前缀缓存：第一句话的首字从十几秒降到约 1 秒
- **只用本机模型**：`mlx_server/dsh-axis/lock.patch.yml` 排在所有配置层之后，网页上改不掉：
  模型提供方只有经 :1234 的本机模型（网页上加的外部 API 不生效，「设置 → 模型」页也去掉了），
  DeepSeek 官方 API 与账号登录、DeepSeek 联网搜索、反馈都关掉。模型的 `web_search`
  工具还在，调用时报搜索提供方未注册；直接抓网页的 `web_fetch` 照常可用
- **MCP 服务器**：「设置 → MCP 服务器」里增删改、启停 MCP 服务器，保存即生效，不用重启；
  新会话里工具名是 `mcp__名称__工具名`，所有智能体预设都能用。两种：本地命令（stdio，比如
  `npx -y @modelcontextprotocol/server-filesystem /Users/你/Projects`，npm 包可从 npmmirror
  下载）和 HTTP 服务（streamable-http，可带请求头）。每个服务器显示连上没有、几个工具，连不上时
  显示原因（比如命令找不到）。配置是 profile `cordis.patch.yml` 里的 `axis-mcp` 一条，
  环境变量与请求头明文存放（文件只有本账户能读）；读写走 dsh 的登录通道，没登录的请求一律拒绝。
  - 本地命令以你的账户权限运行，只加信任的服务器；会去调外部大模型的服务器不要接，否则就
    不再是只用本机模型
  - 服务的 PATH 只有系统目录、Homebrew 与自带的 Node（`npx` 用的就是它），别处的命令写完整路径
  - 要读写的目录别放在桌面、文稿：会触发 macOS 授权弹窗，没人点时服务会卡住
  - 工具越多，每次请求占的上下文越多，本机模型也越容易用错，只接用得上的
- **遥测**：锁定补丁关掉了遥测，启动 dsh 时也设了 `DSH_TELEMETRY_DISABLED=1`，
  不向 DeepSeek 回传任何数据

日志与记录都在 `~/.axis_log`：

```
server.log        服务日志（splash、strata 与 dsh 的输出也在里面，分别带 [splash]、[strata]、[dsh] 前缀）
update.log        应用内「更新」的输出；build.log 是编译菜单栏应用的输出
update-status     应用内「更新」的进度（第几步、结果或失败原因），面板据此显示
install.log       网页上点「重新安装」时 install.sh 的输出（只留最近一次）
app.log           菜单栏应用自己的日志
contexts/         请求上下文（每次请求一份 JSON，最多留 200 份）
dsh-sessions/     网页界面的对话记录（dsh 的会话文件）
```

## 选模型

推荐 **Unsloth 的 Qwen3.8-27B GGUF，版本 UD-Q4_K_XL**（约 17.6 GB，带视觉投影，
能看图）：在「模型库」粘贴 `unsloth/Qwen3.8-27B-GGUF`、选 `UD-Q4_K_XL`，
落到 `<模型根目录>/Qwen3.8-27B-GGUF-UD-Q4_K_XL/`。内存小于 32 GB 时可在同一
仓库里选更小的版本。

splash 1.7.7 支持下面 7 个家族（及其微调版），按模型配置判定，与仓库名无关。
格式可以是 GGUF（Unsloth 的 1–8 bit 各版本，含 UD 混合精度），也可以是 MLX 量化
（affine 2–8bit、mxfp4、nvfp4）。不支持的模型在「从目录加载」时会直接给出原因。

| 家族 | GGUF 例子 | MLX 例子 | 草稿模型 |
|---|---|---|---|
| Qwen4-35B-A3B（原生 1M 上下文） | `unsloth/Qwen4-35B-A3B-GGUF` 或社区破甲版 | `mlx-community/Qwen4-35B-A3B-4bit` | `RadixArk/Qwen4-35B-A3B-Dflash2` |
| Qwen3.8-27B（dense） | `unsloth/Qwen3.8-27B-GGUF` 选 `UD-Q4_K_XL` | `mlx-community/Qwen3.8-27B-4bit` | `incoai/Qwen3.8-27B-DFlash2` |
| Qwen3.6-35B-A3B（MoE 激活 3B） | `unsloth/Qwen3.6-35B-A3B-GGUF` | `mlx-community/Qwen3.6-35B-A3B-8bit` | `incoai/Qwen3.6-35B-A3B-DFlash2` |
| Qwen3.8-Flash-Next | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`（未在本机实测；可选走 Strata 流式/Gyro） | — | `incoai/Qwen3.8-Flash-Next-DFlash2` |
| Qwen3.5-122B-A10B（Ornith-1.5-122B） | — | — | `incoai/Ornith-1.5-122B-DFlash2` |
| Flint | — | — | `incoai/Flint-DFlash2` |
| Inkling-2-Mini | — | — | `incoai/Inkling-2-Mini-DFlash2` |

草稿模型不用手动下：使用 splash 第一次加载某个家族的模型时，服务会自动下载对应的草稿
（1–4 GB，放在模型目录下），下完自动加载；下载期间正在用的模型照常可用（走 Strata 引擎时不需草稿）。

两个常用模型的速度（M3 Max 128GB，实测）：

| 模型 | 冷预填 | 3 万 token 系统提示首次请求 | 解码 |
|---|---|---|---|
| Qwen3.6-35B-A3B-8bit（MoE，MLX） | 约 1400 tok/s | 约 20 秒 | 约 180 tok/s |
| Qwen3.8-27B UD-Q4_K_XL（dense，GGUF） | 约 330 tok/s | 约 90 秒 | 约 94 tok/s |
| Qwen3.8-27B oQ4（dense，MLX） | 约 280 tok/s | 约 105 秒 | 约 88 tok/s |

同一个 Claude Code 小编码任务（读文件→加函数→写测试，1.4 万 token 系统提示）在
27B GGUF 上：全冷启动 66 秒，同项目再开一个会话 17 秒。

冷预填只发生在一组工具第一次出现、或项目第一次请求时，之后命中前缀缓存，只算
新增部分。27B 首次加载约 90 秒（含 Neural Engine 校准），之后再加载同一模型约
17 秒。

Apple Silicon 的瓶颈是内存带宽，每步只读激活参数，所以 **MoE 远快于同尺寸
dense**；也别为了速度牺牲量化精度——8bit 比 4bit 在代码任务上强不少
（HumanEval 相差约 5.5 个点）。mlx-community 的 MLX 转换版多数不带视觉处理器
配置，服务会按纯文本加载；GGUF 版靠同目录的 `mmproj-*.gguf` 看图。

已有 bf16 权重的话，本地量化比重新下载快得多（需另装 `pip install mlx-lm`）：

```python
from mlx_lm import convert
convert(hf_path="path/to/bf16", mlx_path="path/to/8bit", quantize=True, q_bits=8)
```
实测 67 GB bf16 转 8bit 只要 48 秒。

## 接口

```
POST /v1/messages          Anthropic 协议（支持 stream），转发给当前推理引擎（splash / strata）
POST /v1/messages/count_tokens
POST /chat/completions     OpenAI/DeepSeek 协议（dsh 用，支持 stream），转发给当前推理引擎；
                           /v1/chat/completions 同
POST /v1/responses         OpenAI Responses 协议，转发给当前推理引擎
GET  /v1/models            模型列表（axis_model 与当前模型，含能否看图）
GET  /health               status：loading=正在加载模型，ok=可用，standby=待命（error 给原因）；
                           model_path 是当前模型目录，engine 是当前引擎（splash/strata），
                           pending 是等草稿下完再加载的模型；
                           web 是网页界面的状态（running/starting/failed/missing/off 与原因）
GET  /stats                TPM/RPM、缓存命中率（窗口与累计）、内存（GiB）、engine（当前引擎）、
                           最近请求的首字延迟与生成/预填速度、上下文上限、正在处理的请求及其
                           预填进度、温度与内存压力
GET  /contexts             最近请求；/contexts/<id> 取完整上下文
GET|POST /config           采样参数
GET  /models/available     可切换模型（含 engine、engines、streaming）；POST /model/switch 切换，
                           支持可选 "engine": "auto"|"splash"|"strata"（失败时回到原来的模型）
POST /model/inspect        检查任意目录能否加载（含模型家族、engine、engines、streaming）
POST /hub/resolve          解析粘贴的链接/仓库名，返回体积等信息；GGUF 仓库另给 variants（各版本）
POST /install              在后台跑仓库的 install.sh（网页上的「重新安装」按钮），GET /install
                           看是否在跑与最近 40 行输出
POST /hub/download         下载；GGUF 仓库用 variant 选版本，落到 <模型根目录>/<仓库名>-<版本名>/；
                           /hub/status 查进度；/hub/stop 停止
其他路径                    网页界面（dsh）：页面、/api、WebSocket 原样转给它；/v1/ 下的
                           未知路径不转，回接口格式的 404
```

命令行启动参数新增 `--engine auto|splash|strata`（默认 `auto`，`splash` 优先；含 `strata-*.json`、需 SSD 专家流式加载或未装 `splash` 时自动选 `strata`）。

## 安全

服务只监听 127.0.0.1，但浏览器里的任何网页都能向本机端口发请求，所以另外：

- 只接受 Host 为本机（127.0.0.1、localhost）的请求：挡住 DNS 重绑定，即恶意
  网站把自己的域名解析到 127.0.0.1 后读写本机服务
- 带 Origin 且不是本机页面的请求一律拒绝：外站网页调不了下载、切换模型、读请求
  上下文等接口
- POST 必须是 JSON（`Content-Type: application/json`）：表单这类跨站「简单请求」
  不经 CORS 预检，要求 JSON 就堵上了这条路

Claude Code、dsh 等客户端不带 Origin，不受影响；用 curl 发 POST 时记得带
`-H 'Content-Type: application/json'`。

网页界面（dsh）能在这台机器上执行命令、读写文件，所以它另有一道认证：

- 前两条照样挡在它前面；转给它的 POST 不要求 JSON（上传文件不是 JSON），由它自己的
  令牌与 Cookie 认证。Cookie 是 `SameSite=Strict`，外站网页发的请求带不上
- 登录令牌只写进仅本用户可读（0600）的 `~/Library/Application Support/AxisModel/dsh-login-<端口>.url`，
  不经 HTTP 发给任何人：本机其他账户也连得上 :1234，不能让它们拿到令牌；
  令牌也不进日志
- 「重新安装」（POST /install）和切换模型一样受上面三条保护，外站网页触发不了；本机
  其他账户能触发一次重装（等于重启服务），但改不了跑的内容：脚本是仓库里的 install.sh

## 已知限制

- `splash` 需要 M3 及以上芯片、macOS 26.4+（M1/M2 用不了 `splash`）；仅用可选
  `Strata` 引擎（通过 `server.py` 启动）时支持 Apple Silicon M1+ / macOS 15+
- `splash 1.7.7` 支持 Qwen4-35B-A3B、Qwen3.8-27B、Qwen3.6-35B-A3B、Qwen3.8-Flash-Next、
  Qwen3.5-122B-A10B（Ornith-1.5-122B）、Flint、Inkling-2-Mini 共 7 个家族（见「选模型」）；
  `Strata` 目前主要支持 `Qwen3.8-Flash-Next` 量化 GGUF 与自带 `strata-*.json` 配置的目录，
  不支持 MLX 格式
- 一组新工具第一次出现时要把工具定义段完整算一遍（见「为什么换成 splash」）；
  27B dense 冷预填只有约 330 tok/s，这一步要等一分钟上下，更在意速度可换 35B MoE
- MoE 模型上 splash 默认按耗时决定每轮校验几个草稿 token，同一贪心请求每次输出
  可能不同（`--verify-rows all` 可固定，`bench/` 就这样跑）；并发请求时 splash 的
  批处理会改变数值，贪心输出也不保证逐字一致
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
GGUF 仓库按版本下载时，两份清单都只保留选中版本的文件和视觉投影（整仓动辄几百 GB）。

## 许可

MIT
