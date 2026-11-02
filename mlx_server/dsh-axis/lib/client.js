// Axis Model 品牌的浏览器半边，格式与 dsh 自带插件构建出的 client.js 相同（不经构建，手写）。
//   - 侧栏左上角与对话首屏的标志：占 dsh 留给品牌的三个插槽（sidebar.brand.mark、
//     sidebar.brand.name、conversation.hero.brand.mark），官方品牌行已在 cordis.patch.yml 关掉
//   - 首屏标志旁的「探索未至之境 / 预览版」是 dsh 自己的文案，没有覆盖接口：用样式藏起来，
//     首屏标志自带名字
//   - 页面标题：dsh 把「DeepSeek Harness」写死在布局插件里（会话标题后面也跟着它），
//     在这里换成 Axis Model
window.__ModuleLoader__.load({
	id: "@axis-model/dsh-axis",
	factory: (require) => {
		const { jsx, jsxs } = require("react/jsx-runtime");
		const NAME = "Axis Model";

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

		function AxisName() {
			return jsx("span", {
				style: { fontSize: 17, fontWeight: 650, letterSpacing: "-0.01em", whiteSpace: "nowrap" },
				children: NAME
			});
		}

		/** 首屏：标志加名字。data-axis-hero 供下面的样式找到 dsh 的标语那一栏。 */
		function AxisHero({ size }) {
			return jsxs("span", {
				"data-axis-hero": "",
				style: { display: "inline-flex", alignItems: "center", gap: 10 },
				children: [jsx(AxisMark, { size }), jsx("span", { children: NAME })]
			});
		}

		// 首屏标志所在的那一格后面紧跟着 dsh 的标语与「预览版」
		const STYLE = "span:has([data-axis-hero]) + span { display: none !important; }";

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
