// Axis Model 品牌的浏览器半边，格式与 dsh 自带插件构建出的 client.js 相同（不经构建，手写）。
//   - 侧栏左上角与对话首屏的标志：占 dsh 留给品牌的三个插槽（sidebar.brand.mark、
//     sidebar.brand.name、conversation.hero.brand.mark），官方品牌行已在 cordis.patch.yml 关掉
//   - 首屏标志旁的「探索未至之境 / 预览版」是 dsh 自己的文案，没有覆盖接口：用样式藏起来，
//     首屏标志自带名字
//   - 页面标题：dsh 把「DeepSeek Harness」写死在布局插件里（会话标题后面也跟着它），
//     在这里换成 Axis Model
//   - 侧栏名字下面一行状态：当前模型、在读上下文还是在生成（取自 Axis 服务的 /health、/stats）
window.__ModuleLoader__.load({
	id: "@axis-model/dsh-axis",
	factory: (require) => {
		const { jsx, jsxs } = require("react/jsx-runtime");
		const { useEffect, useState } = require("react");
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
		}

		return { apply, inject };
	}
});
