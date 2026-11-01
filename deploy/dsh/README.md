# dsh (DeepSeek Harness) 接入本地模型

Axis 已自带一份 dsh 作网页界面（浏览器打开 `http://127.0.0.1:1234`，见主 README
「网页界面」），不用另装。本文讲的是自己另装一份 dsh（命令行、headless、tui）接本机模型。

## 安装

```bash
npm install -g @deepseek-ai/dsh@latest      # 当前 0.1.0-rc.6
```

注意：`npx @deepseek-ai/dsh --help` 会报 `command not found`——
包的 bin 名是 `dsh`（指向 lib/bin.js），npx 临时环境里软链建不全。
全局装一次就有稳定入口。

## 配置

把 `cordis.patch.yml` 放到要用的 profile 下（模板更新后也要重新复制一次）：

```bash
cp cordis.patch.yml ~/.dsh/profiles/web/
cp cordis.patch.yml ~/.dsh/profiles/headless/
```

profile 之间配置不共享，每个都要放一份。
只改 `cordis.patch.yml`（用户补丁层），不要动 `cordis.yml`。

两个从源码读出、文档未写的要点：

- `models` 必须显式登记本地模型，否则目录里只有 DeepSeek 官方的
  V4 Flash / V4 Pro，上层根本选不到 `qwen38`。
- `apiKeyEnv` 填的是**环境变量名**而非密钥本身。缺失时报
  `MISSING_CREDENTIAL`，且在请求时才失败、不在加载时，
  容易误以为配置已生效。

`maxTokens` 设为 32768：实测 4096 时，dsh 一次 Write 大文件的输出会在中途
被截断，工具参数只剩半截。splash 自带的客户端启动器也用 32K。

## 使用

```bash
export DEEPSEEK_API_KEY=dummy      # 本地服务不校验，但必须有值

dsh web                            # Web UI, http://127.0.0.1:3080
dsh --profile headless "任务"      # 跑完即退
dsh --profile tui                  # 终端界面
dsh --profile web --dump-config    # 检查配置是否正确合成
```

## 协议差异

dsh 走 OpenAI 兼容协议 `POST {baseURL}/chat/completions`，
与 Claude Code 的 Anthropic `/v1/messages` 不同：

|      | Claude Code    | dsh                      |
|------|----------------|--------------------------|
| 端点 | /v1/messages   | {base}/chat/completions  |
| 流式 | 可选           | 强制（类型写死 true）    |
| 工具结果 | tool_result 块 | role:"tool" + tool_call_id |
| 思考 | —              | 顶层 thinking:{type}     |

两种协议都由 splash 原生处理，服务只把 `/chat/completions` 转到 splash 的
`/v1/chat/completions`，两种客户端共用同一套前缀缓存。

## 注意

dsh 的系统提示与工具集和 Claude Code 不同，第一次请求要整段冷预填一次
（耗时按模型不同，见主 README「选模型」），之后命中前缀缓存。
