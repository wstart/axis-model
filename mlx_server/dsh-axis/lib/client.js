// Axis Model 品牌的浏览器半边，格式与 dsh 自带插件构建出的 client.js 相同（不经构建，手写）。
//   - 侧栏左上角与对话首屏的标志：占 dsh 留给品牌的三个插槽（sidebar.brand.mark、
//     sidebar.brand.name、conversation.hero.brand.mark），官方品牌行已在 cordis.patch.yml 关掉
//   - 首屏标志旁的「探索未至之境 / 预览版」是 dsh 自己的文案，没有覆盖接口：用样式藏起来，
//     首屏标志自带名字
//   - 页面标题：dsh 把「DeepSeek Harness」写死在布局插件里（会话标题后面也跟着它），
//     在这里换成 Axis Model
//   - 侧栏名字下面一行状态：当前模型、在读上下文还是在生成（取自 Axis 服务的 /health、/stats）
//   - 「设置 → MCP 服务器」一页：增删改、启停 MCP 服务器，看连上没有（宿主半边见 mcp.js）
window.__ModuleLoader__.load({
	id: "@axis-model/dsh-axis",
	factory: (require) => {
		const { jsx, jsxs, Fragment } = require("react/jsx-runtime");
		const { useEffect, useState, useSyncExternalStore } = require("react");
		const { IconPlusOutlineRegular, StateDot, Switch } = require("@deepseek-ai/dsh-client-ui-primitives");
		const NAME = "Axis Model";
		const POLL_MS = 2000;

		/** 芯片里一个 A：与菜单栏的芯片图标同一意象。颜色随主题（currentColor）。 */
		function AxisMark({ size = 24 }) {
			return jsxs("svg", {
				width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
				strokeWidth: 1.8, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": "true",
				style: { display: "block", flex: "none" },
				children: [
					jsx("rect", { x: 5, y: 5, width: 14, height: 14, rx: 3 }),
					jsx("path", { d: "M9 2.5V5M15 2.5V5M9 19v2.5M15 19v2.5M2.5 9H5M2.5 15H5M19 9h2.5M19 15h2.5" }),
					jsx("path", { d: "M9.6 15.5 12 8.5l2.4 7M10.4 13.2h3.2" })
				]
			});
		}

		/**
		 * 本机模型此刻的状态：轮询 Axis 服务的 /health 与 /stats（同源，本服务自己的接口）。
		 * 标签页在后台时不轮询。返回 null 表示还没取到。
		 */
		function useAxisStatus() {
			const [status, setStatus] = useState(null);
			useEffect(() => {
				let alive = true;
				let timer;
				const get = async (path) => (await fetch(path, { cache: "no-store" })).json();
				const tick = async () => {
					if (document.visibilityState === "visible") {
						try {
							const health = await get("/health");
							const stats = health.status === "ok" ? await get("/stats") : {};
							if (alive) setStatus({ health, active: stats.active || [], recent: stats.recent || {} });
						} catch {
							if (alive) setStatus({ health: null, active: [], recent: {} });
						}
					}
					if (alive) timer = setTimeout(tick, POLL_MS);
				};
				tick();
				return () => {
					alive = false;
					clearTimeout(timer);
				};
			}, []);
			return status;
		}

		// 颜色与菜单栏图标的约定一致：绿＝可用 · 橙＝加载中、待命 · 灰＝连不上
		const GREEN = "var(--dsw-alias-state-success-primary, #22c55e)";
		const ORANGE = "var(--dsw-alias-state-warn-primary, #f59e0b)";
		const GRAY = "var(--dsw-alias-state-idle-primary, #9ca3af)";

		/**
		 * 状态行的一句话：空闲时是模型名；读上下文时带进度与预计还要多久（按最近的读取速度估），
		 * 生成时带已生成的 token 数；同时有几个请求（别的客户端的也算）就标出来。
		 */
		function describe(status) {
			const h = status.health;
			if (!h) return { color: GRAY, text: "连不上 Axis 服务", title: "" };
			if (h.status === "loading") return { color: ORANGE, text: "正在加载模型…", title: h.loading?.model || "" };
			if (h.status !== "ok") return { color: ORANGE, text: "待命：没有加载模型", title: h.error || "" };
			const reading = status.active.find((r) => r.phase === "prefill");
			let text = h.model;
			if (reading) {
				text = `读取上下文 ${Math.floor(100 * reading.prompt_processed / Math.max(1, reading.prompt_tokens))}%`;
				const left = (reading.prompt_tokens - reading.prompt_processed) / status.recent.prefill_tps;
				if (left >= 2 && Number.isFinite(left)) text += ` · 约 ${Math.round(left)} 秒`;
			} else if (status.active.length === 1) {
				text = `生成中 · ${status.active[0].generated} token`;
			} else if (status.active.length) {
				text = "生成中";
			}
			if (status.active.length > 1) text += ` · ${status.active.length} 个请求`;
			return { color: GREEN, text, title: h.model, busy: status.active.length > 0 };
		}

		function AxisName() {
			const status = useAxisStatus();
			const line = status && describe(status);
			return jsxs("span", {
				// 外面是个按钮，文字默认居中
				style: { display: "flex", flexDirection: "column", alignItems: "flex-start", minWidth: 0,
					lineHeight: 1.2, textAlign: "left" },
				children: [
					jsx("span", {
						style: { fontSize: 17, fontWeight: 650, letterSpacing: "-0.01em", whiteSpace: "nowrap" },
						children: NAME
					}),
					line && jsxs("span", {
						"data-axis-status": "",
						title: line.title,
						style: { display: "flex", alignItems: "center", gap: 5, maxWidth: 176, fontSize: 11.5,
							fontWeight: 400, color: "var(--dsw-alias-label-tertiary, #8a8f98)" },
						children: [
							jsx("span", { className: line.busy ? "axis-busy" : undefined,
								style: { width: 6, height: 6, borderRadius: 3, flex: "none", background: line.color } }),
							jsx("span", { style: { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" },
								children: line.text })
						]
					})
				]
			});
		}

		/** 首屏：标志加名字，下面一行小字。data-axis-hero 供下面的样式找到 dsh 的标语那一栏。 */
		function AxisHero({ size }) {
			return jsxs("span", {
				"data-axis-hero": "",
				style: { display: "inline-flex", flexDirection: "column", alignItems: "center", gap: 6 },
				children: [
					jsxs("span", {
						style: { display: "inline-flex", alignItems: "center", gap: 10 },
						children: [jsx(AxisMark, { size }), jsx("span", { children: NAME })]
					}),
					jsx("span", {
						style: { fontSize: 14, fontWeight: 400, lineHeight: 1.4,
							color: "var(--dsw-alias-label-tertiary, #8a8f98)" },
						children: "完全运行在这台 Mac 上的本地模型"
					})
				]
			});
		}

		// ── 设置 → MCP 服务器 ────────────────────────────────────────────────────────
		// 配置是条目 axis-mcp 的服务器列表，宿主半边（mcp.js）按它接上各个服务器。读写走 dsh 自己的
		// 设置通道 configForms：只有已登录的浏览器能写，存进 profile 的 cordis.patch.yml
		const MCP_NS = "axis-mcp";
		const MCP_STATUS = "/api/axis-mcp/status";
		const HTTP = "streamable-http";
		const MCP_NAME = /^[A-Za-z0-9_-]{1,32}$/;
		const ENV_NAME = /^[A-Za-z_][A-Za-z0-9_]*$/;
		const HEADER_NAME = /^[!#$%&'*+.^_`|~0-9A-Za-z-]+$/;
		const BLANK = { name: "", transport: "stdio", command: "", args: "", env: "", url: "", headers: "", npmMirror: true };

		/** 文本框里一行一项：去掉首尾空白，跳过空行。 */
		function lines(text) {
			return text.split("\n").map((line) => line.trim()).filter(Boolean);
		}

		/** 「名称=值」「名称: 值」这样一行一对的文本 → 对象；格式不对的那行原样报出来。 */
		function pairs(text, sep, what, valid) {
			const out = {};
			for (const line of lines(text)) {
				const at = line.indexOf(sep);
				const key = at > 0 ? line.slice(0, at).trim() : "";
				if (!valid.test(key)) throw new Error(`${what}「${line}」要写成 名称${sep}值`);
				out[key] = line.slice(at + 1).trim();
			}
			return out;
		}

		function draftOf(s) {
			return {
				name: s.name, transport: s.transport, command: s.command, args: s.args.join("\n"),
				env: Object.entries(s.env).map(([k, v]) => `${k}=${v}`).join("\n"), url: s.url,
				headers: Object.entries(s.headers).map(([k, v]) => `${k}: ${v}`).join("\n"), npmMirror: s.npmMirror
			};
		}

		/** 编辑区的草稿 → 一条服务器配置；不合格就抛出给人看的说明。taken：别的服务器已用的名称。 */
		function serverOf(draft, enabled, taken) {
			const name = draft.name.trim();
			if (!MCP_NAME.test(name)) throw new Error("名称只能用字母、数字、- 和 _，最多 32 个字符");
			if (taken.includes(name)) throw new Error(`已经有一个叫 ${name} 的服务器`);
			if (draft.transport === HTTP) {
				const url = draft.url.trim();
				if (!/^https?:\/\/[^\s/]+/.test(url)) throw new Error("地址要以 http:// 或 https:// 开头");
				return { name, enabled, transport: HTTP, url, headers: pairs(draft.headers, ":", "请求头", HEADER_NAME) };
			}
			const command = draft.command.trim();
			if (!command) throw new Error("填上要运行的命令，比如 npx");
			return { name, enabled, transport: "stdio", command, args: lines(draft.args),
				env: pairs(draft.env, "=", "环境变量", ENV_NAME), npmMirror: draft.npmMirror };
		}

		/** 写回时只留与类型相关的字段，profile 里读起来清楚；其余字段由 schema 补默认值。 */
		function compact(s) {
			return s.transport === HTTP
				? { name: s.name, enabled: s.enabled, transport: HTTP, url: s.url, headers: s.headers }
				: { name: s.name, enabled: s.enabled, transport: "stdio", command: s.command, args: s.args,
					env: s.env, npmMirror: s.npmMirror };
		}

		/** 状态点与一句话。status：状态接口按名称排好的结果，还没取到时是 null。 */
		function mcpState(server, status) {
			if (!server.enabled) return ["idle", "已停用"];
			const s = status?.[server.name];
			if (s?.state === "connected") return ["done", `已连接 · ${s.tools} 个工具`];
			if (s?.state === "failed") return ["error", `连接失败：${s.error || "60 秒内没有拿到工具"}`];
			// 刚保存时宿主还在按新列表重载，状态里可能还是旧的
			return ["ongoing", "连接中…"];
		}

		/** 每个服务器连上没有：轮询宿主半边的状态接口（要登录，同源请求自动带 Cookie）。 */
		function useMcpStatus() {
			const [status, setStatus] = useState(null);
			useEffect(() => {
				let alive = true;
				let timer;
				const tick = async () => {
					if (document.visibilityState === "visible") {
						try {
							const r = await fetch(MCP_STATUS, { cache: "no-store" });
							const body = r.ok ? await r.json() : null;
							if (alive && body) setStatus(Object.fromEntries(body.servers.map((s) => [s.name, s])));
						} catch {
							// dsh 重启的那一下取不到，下一轮再取
						}
					}
					if (alive) timer = setTimeout(tick, POLL_MS);
				};
				tick();
				return () => {
					alive = false;
					clearTimeout(timer);
				};
			}, []);
			return status;
		}

		function McpRow({ server, status, locked, onToggle, onEdit, onDelete }) {
			const [confirming, setConfirming] = useState(false);
			const [dot, text] = mcpState(server, status);
			const http = server.transport === HTTP;
			const detail = http ? server.url : [server.command, ...server.args].join(" ");
			const button = (className, label, onClick, disabled = locked) =>
				jsx("button", { type: "button", className, disabled, onClick, children: label });
			return jsxs("li", {
				className: "axis-mcp-card",
				children: [
					jsxs("div", {
						className: "axis-mcp-head",
						children: [
							jsxs("span", {
								className: "axis-mcp-identity",
								children: [
									jsx("span", { className: "axis-mcp-name", children: server.name }),
									jsx("span", { className: "axis-mcp-tag", children: http ? "HTTP" : "本地命令" })
								]
							}),
							jsx("span", {
								className: "axis-mcp-actions",
								children: confirming
									? jsxs(Fragment, { children: [
										button("axis-mcp-danger", "确认删除", onDelete),
										button("axis-mcp-btn", "取消", () => setConfirming(false), false)
									] })
									: jsxs(Fragment, { children: [
										jsx(Switch, { checked: server.enabled, label: `启用 ${server.name}`, disabled: locked, onChange: onToggle }),
										button("axis-mcp-btn", "编辑", onEdit),
										button("axis-mcp-danger", "删除", () => setConfirming(true))
									] })
							})
						]
					}),
					jsx("div", { className: "axis-mcp-detail", title: detail, children: detail }),
					jsxs("div", { className: "axis-mcp-state", children: [jsx(StateDot, { state: dot }), jsx("span", { children: text })] })
				]
			});
		}

		function McpEditor({ title, initial, busy, error, onEdit, onCancel, onSave }) {
			const [d, setD] = useState(initial);
			const http = d.transport === HTTP;
			// 改了草稿，上一次保存报的错就不再作数
			const change = (patch) => {
				setD({ ...d, ...patch });
				onEdit();
			};
			const input = (key, placeholder, rows) => jsx(rows ? "textarea" : "input", {
				className: "axis-mcp-input", name: key, value: d[key], placeholder, rows, spellCheck: false, autoComplete: "off",
				autoFocus: key === "name", onChange: (e) => change({ [key]: e.target.value })
			});
			// 说明放在 label 外面：读屏读到的名字只是标题
			const field = (label, control, hint) => jsxs("div", {
				className: "axis-mcp-field",
				children: [
					jsxs("label", { className: "axis-mcp-field", children: [jsx("span", { className: "axis-mcp-label", children: label }), control] }),
					hint && jsx("span", { className: "axis-mcp-hint", children: hint })
				]
			});
			const kind = (value, label) => jsx("button", {
				type: "button", "aria-pressed": d.transport === value, onClick: () => change({ transport: value }), children: label
			});
			return jsxs("li", {
				className: "axis-mcp-editor",
				children: [
					jsx("div", { className: "axis-mcp-editor-title", children: title }),
					field("名称", input("name", "files"), "字母、数字、- 或 _，最多 32 个字符；工具名是 mcp__名称__工具名"),
					jsxs("div", {
						className: "axis-mcp-field",
						children: [
							jsx("span", { className: "axis-mcp-label", children: "类型" }),
							jsxs("div", { className: "axis-mcp-seg", role: "group", children: [kind("stdio", "本地命令"), kind(HTTP, "HTTP 服务")] })
						]
					}),
					// 两种类型的输入框各成一组、key 不同：切换时整组重建，不复用另一组的输入框
					http ? jsxs(Fragment, { children: [
						field("地址", input("url", "http://127.0.0.1:3000/mcp")),
						field("请求头（一行一个，名称: 值）", input("headers", "Authorization: Bearer …", 3),
							"会明文存进配置文件（只有你的账户能读）")
					] }, "http") : jsxs(Fragment, { children: [
						field("命令", input("command", "npx"),
							"不在 Homebrew、系统目录里的命令要写完整路径，比如 /Users/你/.local/bin/uvx"),
						field("参数（一行一个）", input("args", "-y\n@modelcontextprotocol/server-filesystem\n/Users/你/Projects", 4),
							"要读写的目录别放在桌面、文稿里：会弹 macOS 授权，没人点时服务会卡住"),
						field("环境变量（一行一个，名称=值）", input("env", "GITHUB_TOKEN=…", 3),
							"服务器拿不到本机的环境变量，要用的都写在这里；会明文存进配置文件（只有你的账户能读）"),
						jsxs("div", {
							className: "axis-mcp-switch",
							children: [
								jsxs("span", { children: [
									jsx("span", { className: "axis-mcp-label", children: "npm 包从国内镜像下载" }),
									jsx("span", { className: "axis-mcp-hint", children: "用 npx 启动的服务器第一次运行要下载，开着更快" })
								] }),
								jsx(Switch, { checked: d.npmMirror, label: "npm 包从国内镜像下载", onChange: (on) => change({ npmMirror: on }) })
							]
						})
					] }, "stdio"),
					error && jsx("p", { className: "axis-mcp-error", role: "alert", children: error }),
					jsxs("div", {
						className: "axis-mcp-editor-actions",
						children: [
							jsx("button", { type: "button", className: "axis-mcp-btn", onClick: onCancel, children: "取消" }),
							jsx("button", { type: "button", className: "axis-mcp-primary", disabled: busy, onClick: () => onSave(d),
								children: busy ? "保存中…" : "保存" })
						]
					})
				]
			});
		}

		/** form：configForms 里 axis-mcp 那一项（getSnapshot / subscribe / mutate）。 */
		function McpSection({ form }) {
			const snap = useSyncExternalStore(form.subscribe, form.getSnapshot);
			const status = useMcpStatus();
			const [editing, setEditing] = useState(null);       // null 没在编辑，"" 新加，否则是在改的那个名称
			const [busy, setBusy] = useState(false);
			const [error, setError] = useState("");
			const [saved, setSaved] = useState(0);
			useEffect(() => {
				if (!saved) return;
				const timer = setTimeout(() => setSaved(0), 4000);
				return () => clearTimeout(timer);
			}, [saved]);
			const ready = snap.status === "ready";
			const servers = snap.value?.servers ?? [];
			const locked = busy || !ready || !snap.writable;
			const open = (name) => {
				setError("");
				setEditing(name);
			};

			// 整份列表写回。一次只写一份：下一次改动要基于宿主接受之后的列表
			const write = async (list) => {
				setBusy(true);
				setError("");
				try {
					if (await form.mutate([{ op: "set", path: ["servers"], value: list.map(compact) }])) {
						setSaved(Date.now());
						return true;
					}
					setError("没有保存上：配置刚被别处改过，已重新读取，请再试一次");
				} catch (e) {
					setError(`保存失败：${e?.message || e}`);
				} finally {
					setBusy(false);
				}
				return false;
			};
			const save = async (draft) => {
				const old = servers.find((s) => s.name === editing);
				let server;
				try {
					server = serverOf(draft, old?.enabled ?? true, servers.filter((s) => s !== old).map((s) => s.name));
				} catch (e) {
					setError(e.message);
					return;
				}
				if (await write(old ? servers.map((s) => (s === old ? server : s)) : [...servers, server])) setEditing(null);
			};
			const editor = (title, initial) => jsx(McpEditor, {
				title, initial, busy, error, onSave: save,
				onEdit: () => setError(""),
				onCancel: () => open(null)
			}, editing || "new");

			return jsxs("div", {
				className: "axis-mcp",
				children: [
					jsx("h2", { children: "MCP 服务器" }),
					jsx("p", { className: "axis-mcp-intro", children: "接上 MCP 服务器，智能体就能用它提供的工具。保存后立即生效，新开的会话里工具名是 mcp__名称__工具名。" }),
					jsx("p", { className: "axis-mcp-notice", children: "本地命令以你的账户权限在这台 Mac 上运行，只添加信任的服务器。会去调用外部大模型的服务器不要接：那样就不再只用本机模型了。" }),
					snap.status === "loading" && jsx("p", { className: "axis-mcp-hint", children: "正在读取配置…" }),
					ready && !snap.writable && jsx("p", { className: "axis-mcp-notice", children: "配置文件现在不可写，只能查看。" }),
					saved > 0 && jsx("p", { className: "axis-mcp-saved", role: "status", children: "已保存，正在按新配置连接。" }),
					error && editing === null && jsx("p", { className: "axis-mcp-error", role: "alert", children: error }),
					ready && jsxs("ul", {
						className: "axis-mcp-rows",
						children: [
							servers.length === 0 && editing !== "" && jsx("li", { className: "axis-mcp-empty", children: "还没有 MCP 服务器" }),
							servers.map((s, i) => s.name === editing ? editor(`编辑 ${s.name}`, draftOf(s)) : jsx(McpRow, {
								server: s, status, locked,
								onToggle: (on) => write(servers.map((x) => (x === s ? { ...x, enabled: on } : x))),
								onEdit: () => open(s.name),
								onDelete: () => write(servers.filter((x) => x !== s))
							}, `${i}:${s.name}`)),
							editing === "" && editor("添加 MCP 服务器", BLANK)
						]
					}),
					ready && editing === null && jsxs("button", {
						type: "button", className: "axis-mcp-btn axis-mcp-add", disabled: locked, onClick: () => open(""),
						children: [jsx(IconPlusOutlineRegular, { size: 14 }), "添加 MCP 服务器"]
					})
				]
			});
		}

		// 颜色、圆角都取 dsh 的主题变量（与官方「模型」设置页同一套），浅色、深色自动跟着变
		const MCP_STYLE = `
.axis-mcp { max-width: 720px; color: var(--dsw-alias-label-primary); display: flex; flex-direction: column; gap: 12px; }
.axis-mcp h2 { margin: 0; font-size: 16px; font-weight: 500; line-height: 24px; }
.axis-mcp-intro { margin: 0; color: var(--dsw-alias-label-tertiary); font-size: 14px; line-height: 22px; }
.axis-mcp-notice, .axis-mcp-saved, .axis-mcp-error, .axis-mcp-hint { margin: 0; font-size: 12px; line-height: 18px; }
.axis-mcp-notice { color: var(--dsw-alias-state-warn-label); }
.axis-mcp-saved { color: var(--dsw-alias-state-success-primary); }
.axis-mcp-error { color: var(--dsw-alias-state-error-primary); }
.axis-mcp-hint { color: var(--dsw-alias-label-tertiary); font-weight: 400; }
.axis-mcp-rows { display: flex; flex-direction: column; gap: 8px; margin: 4px 0 0; padding: 0; list-style: none; }
.axis-mcp-card { display: flex; flex-direction: column; gap: 6px; padding: 12px 14px; border: .5px solid var(--dsw-alias-settings-card-stroke); border-radius: var(--dsw-radius-xl); background: var(--dsw-alias-settings-card-fill); }
.axis-mcp-head { display: flex; align-items: center; gap: 10px; }
.axis-mcp-identity { display: inline-flex; align-items: center; gap: 6px; min-width: 0; }
.axis-mcp-name { font-size: 14px; font-weight: 500; line-height: 22px; }
.axis-mcp-tag { flex: none; padding: 1px 6px; border: .5px solid var(--dsw-alias-border-l3); border-radius: var(--dsw-radius-xs); color: var(--dsw-alias-label-secondary); font-size: 11px; line-height: 16px; }
.axis-mcp-actions { display: inline-flex; align-items: center; gap: 4px; margin-left: auto; }
.axis-mcp-detail { overflow: hidden; color: var(--dsw-alias-label-secondary); font-family: var(--ds-font-family-code); font-size: 12px; line-height: 18px; text-overflow: ellipsis; white-space: nowrap; }
.axis-mcp-state { display: flex; align-items: center; gap: 6px; color: var(--dsw-alias-label-tertiary); font-size: 12px; line-height: 18px; }
.axis-mcp-state > span:last-child { min-width: 0; overflow-wrap: anywhere; }
.axis-mcp-btn, .axis-mcp-primary, .axis-mcp-danger { box-sizing: border-box; display: inline-flex; align-items: center; justify-content: center; gap: 4px; height: 32px; padding: 0 14px; border: none; border-radius: var(--dsw-radius-md); background: none; font: inherit; font-size: 14px; line-height: 22px; cursor: pointer; }
.axis-mcp-btn { border: .5px solid var(--dsw-alias-border-l3); color: var(--dsw-alias-label-primary); }
.axis-mcp-btn:hover:not(:disabled) { background: var(--dsw-alias-interactive-bg-hover-solid); }
.axis-mcp-primary { background: var(--dsw-alias-button-primary-fill); color: var(--dsw-alias-label-primary-foreground); }
.axis-mcp-primary:hover:not(:disabled) { background: var(--dsw-alias-button-primary-hover); }
.axis-mcp-danger { color: var(--dsw-alias-state-error-primary); }
.axis-mcp-danger:hover:not(:disabled) { background: var(--dsw-alias-interactive-bg-hover-danger); }
.axis-mcp-actions .axis-mcp-btn, .axis-mcp-actions .axis-mcp-danger { height: 28px; padding: 0 10px; border-radius: var(--dsw-radius-sm); font-size: 12px; line-height: 18px; }
.axis-mcp button:disabled { opacity: .4; cursor: default; }
.axis-mcp button:focus-visible { outline: none; box-shadow: 0 0 0 2px var(--dsw-focus-ring-color, var(--dsw-alias-state-business-primary)); }
.axis-mcp-add { width: 100%; height: 44px; border: 1px dashed var(--dsw-alias-border-l3); border-radius: var(--dsw-radius-lg); }
.axis-mcp-empty { padding: 4px 0; color: var(--dsw-alias-label-tertiary); font-size: 13px; line-height: 20px; }
.axis-mcp-editor { display: flex; flex-direction: column; gap: 14px; padding: 14px 16px; border-radius: var(--dsw-radius-lg); background: var(--dsw-alias-bg-module-platform); }
.axis-mcp-editor-title { font-size: 14px; font-weight: 500; line-height: 22px; }
.axis-mcp-field { display: flex; flex-direction: column; gap: 6px; }
.axis-mcp-label { color: var(--dsw-alias-label-secondary); font-size: 12px; font-weight: 500; line-height: 18px; }
.axis-mcp-input { box-sizing: border-box; width: 100%; height: 32px; padding: 0 10px; border: .5px solid var(--dsw-alias-border-l4); border-radius: var(--dsw-radius-md); background: var(--dsw-alias-bg-layer-1); color: var(--dsw-alias-label-primary); font: inherit; font-size: 14px; line-height: 22px; }
textarea.axis-mcp-input { height: auto; padding: 6px 10px; resize: vertical; font-family: var(--ds-font-family-code); font-size: 13px; line-height: 20px; }
.axis-mcp-seg { display: inline-flex; align-self: flex-start; gap: 2px; padding: 2px; border: .5px solid var(--dsw-alias-border-l3); border-radius: var(--dsw-radius-md); }
.axis-mcp-seg button { height: 28px; padding: 0 12px; border: none; border-radius: var(--dsw-radius-sm); background: none; color: var(--dsw-alias-label-secondary); font: inherit; font-size: 13px; cursor: pointer; }
.axis-mcp-seg button:hover:not([aria-pressed="true"]) { background: var(--dsw-alias-interactive-bg-hover); }
.axis-mcp-seg button[aria-pressed="true"] { background: var(--dsw-alias-bg-layer-1); color: var(--dsw-alias-label-primary); box-shadow: inset 0 0 0 1px var(--dsw-static-neutral-bluish-400); }
.axis-mcp-switch { display: flex; align-items: center; justify-content: space-between; gap: 16px; }
.axis-mcp-switch > span { display: flex; flex-direction: column; gap: 2px; }
.axis-mcp-editor-actions { display: flex; justify-content: flex-end; gap: 8px; }
`;

		// 首屏标志所在的那一格后面紧跟着 dsh 的标语与「预览版」；侧栏的品牌按钮只有一行高，
		// 放开让状态行显示出来（外面那一行有 60px）；状态点在模型忙时闪
		const STYLE = "span:has([data-axis-hero]) + span { display: none !important; }"
			+ "button:has([data-axis-status]) { height: auto !important; overflow: visible !important; }"
			+ "@keyframes axis-pulse { 50% { opacity: .35; } }"
			+ ".axis-busy { animation: axis-pulse 1.2s ease-in-out infinite; }";

		const inject = ["slots"];
		function apply(ctx) {
			ctx.slots.inject("sidebar.brand.mark", () => ctx.slots.inject("sidebar.brand.name", function* () {
				yield ctx.slots.register({ name: "sidebar.brand.mark" }, AxisMark);
				yield ctx.slots.register({ name: "sidebar.brand.name" }, AxisName);
			}));
			ctx.slots.inject("conversation.hero.brand.mark", function* () {
				yield ctx.slots.register({ name: "conversation.hero.brand.mark" }, AxisHero);
			});
			ctx.effect(() => {
				const style = document.createElement("style");
				style.dataset.plugin = "@axis-model/dsh-axis";
				style.textContent = STYLE;
				document.head.append(style);
				const rename = () => {
					if (document.title.includes("DeepSeek Harness")) {
						document.title = document.title.replace("DeepSeek Harness", NAME);
					}
				};
				const watch = new MutationObserver(rename);
				watch.observe(document.head, { subtree: true, childList: true, characterData: true });
				rename();
				return () => {
					watch.disconnect();
					style.remove();
				};
			}, "axis: hero headline and page title");
			// 设置里的「MCP 服务器」页，宿主提供 axis-mcp 这一项时才有。configForms 由 dsh 的设置
			// 插件提供，没有它时品牌部分照常
			ctx.inject(["slots", "configForms"], (child) => {
				const raw = child.configForms.get(MCP_NS);
				const form = {
					subscribe: (listener) => raw.subscribe(listener),
					getSnapshot: () => raw.getSnapshot(),
					mutate: (ops) => raw.mutate(ops)
				};
				child.effect(() => child.configForms.whileServed([MCP_NS], () => child.slots.inject("settings.section",
					() => child.slots.register({
						name: "settings.section",
						id: MCP_NS,
						order: 12,
						label: () => "MCP 服务器"
					}, () => jsx(McpSection, { form })))), "axis: mcp settings page");
				child.effect(() => {
					const style = document.createElement("style");
					style.dataset.plugin = "@axis-model/dsh-axis";
					style.textContent = MCP_STYLE;
					document.head.append(style);
					return () => style.remove();
				}, "axis: mcp settings style");
			});
		}

		return { apply, inject };
	}
});
