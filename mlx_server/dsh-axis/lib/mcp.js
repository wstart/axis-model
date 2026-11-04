// MCP 服务器管理的宿主半边（条目 axis-mcp）：配置是一份服务器列表，网页「设置 → MCP 服务器」
// 经 dsh 的设置通道读写它（只有已登录的浏览器能写：stdio 服务器能在本机跑任意命令）。
//   - 每个启用的服务器挂一个 dsh 自带的 MCP 客户端（@deepseek-ai/dsh-mcp-client）。挂在宿主
//     这一层，工具进全局工具表，所有智能体、所有预设都能用，名字是 mcp__<名称>__<工具>
//   - 列表是 volatile 字段：dsh 的设置通道只读写这种字段。改了不重载本条目，Loader 把新值放进
//     运行中的引用、发 loader/volatile-update，这里据此只重连改了的那几个服务器
//   - /api/axis-mcp/status 给设置页看每个服务器连上没有、有几个工具、连不上的原因（同样要登录）
import z from "@deepseek-ai/schemastery";
import * as mcpClient from "@deepseek-ai/dsh-mcp-client";

// npx 之类从 npm 下载服务器时走国内镜像
const NPM_MIRROR = "https://registry.npmmirror.com";
// 接上（或重连）后这么久还没有工具，算连接失败（第一次用 npx 要下载，给足时间）
const CONNECT_GRACE_MS = 60_000;
const STATUS_PATH = "/api/axis-mcp/status";

const Server = z.object({
	name: z.string().pattern(/^[A-Za-z0-9_-]{1,32}$/).required(),
	enabled: z.boolean().default(true),
	transport: z.union(["stdio", "streamable-http"]).default("stdio"),
	command: z.string().default(""),
	args: z.array(z.string()).default([]),
	env: z.dict(z.string()).default({}),
	url: z.string().default(""),
	headers: z.dict(z.string()).default({}),
	npmMirror: z.boolean().default(false),
});

export const Config = z.object({ servers: z.array(Server).default([]).volatile() });
export const inject = ["tools"];

/** 设置页里的一条换成 dsh MCP 客户端的配置。 */
export function clientConfig(server) {
	if (server.transport === "streamable-http") {
		return { serverName: server.name, transport: "streamable-http", url: server.url, headers: server.headers };
	}
	const env = server.npmMirror ? { npm_config_registry: NPM_MIRROR, ...server.env } : server.env;
	return { serverName: server.name, transport: "stdio", command: server.command, args: server.args, env };
}

export function apply(ctx, config) {
	// 让设置页能读写本条目（同 dsh 自带的 ui-settings-general）
	ctx.inject(["settings"], (child) => {
		child.effect(() => child.settings.configure({ auto: false }, ctx.fiber));
	});
	// 名称 → 正在跑的客户端。改动排队逐个处理：同名的服务器改了配置，要等旧连接断开、
	// 名称释放（dispose 返回时已完成）才能按新配置再接
	const running = new Map();
	// 连不上的原因：MCP 客户端只记一条 warn 级日志（mcp-client(名称): connection attempt failed: …），
	// dsh 默认不留 warn，也不打到控制台。这里自己收一份，每个服务器只留最近一次
	const reasons = new Map();
	ctx.logger.exporter({
		levels: { default: 2 },
		export: (message) => {
			const m = /^mcp-client\(([^)]+)\): connection attempt failed: (.*)$/s.exec(String(message.args[0]));
			if (m) reasons.set(m[1], { ts: message.ts, text: m[2] });
		},
	});
	let queue = Promise.resolve();
	const sync = () => {
		queue = queue.then(async () => {
			// 名称 → 客户端配置的 JSON。引用里的值是冻结的，MCP 客户端校验时会往对象里补默认值，
			// 冻结的过不了校验（插件不启动，也不报连不上），所以下面挂的是 JSON 解出来的普通副本
			const wanted = new Map();
			for (const server of config.servers.get()) {
				if (server.enabled && !wanted.has(server.name)) wanted.set(server.name, JSON.stringify(clientConfig(server)));
			}
			for (const [name, client] of running) {
				if (wanted.get(name) === client.key) continue;
				running.delete(name);
				await client.fiber.dispose();
			}
			for (const [name, key] of wanted) {
				if (running.has(name)) continue;
				const fiber = ctx.plugin(mcpClient, JSON.parse(key));
				running.set(name, { key, fiber, since: Date.now() });
				// 配置被拒之类的启动失败没有上面那条日志，原因从这里拿
				fiber.then(undefined, (error) => reasons.set(name, { ts: Date.now(), text: String(error).split("\n")[0] }));
			}
		}).catch((error) => ctx.logger.error(error));
	};
	sync();
	ctx.on("loader/volatile-update", sync);
	ctx.inject(["connection"], (child) => {
		child.connection.registerFetchRoute(child, {
			path: STATUS_PATH,
			methods: ["GET"],
			requestBody: "buffered",
			fetch: () => Response.json({ servers: status(ctx, config.servers.get(), running, reasons) }),
		});
	});
}

/**
 * 每个服务器：停用、连接中、已连接（几个工具）、连接失败（带原因）。工具数取自全局工具表。
 * 这次接上之后报过连接失败的立刻算失败（客户端还在后台重试，连上了就变回已连接）；
 * 没报错也一直没有工具的，等满 CONNECT_GRACE_MS 才算失败。
 */
function status(ctx, servers, running, reasons) {
	const tools = ctx.tools.schemas().map((t) => t.name);
	return servers.map((s) => {
		if (!s.enabled) return { name: s.name, state: "disabled", tools: 0 };
		const count = tools.filter((name) => name.startsWith(`mcp__${s.name}__`)).length;
		if (count > 0) return { name: s.name, state: "connected", tools: count };
		const since = running.get(s.name)?.since ?? Date.now();
		const reason = reasons.get(s.name);
		if (reason && reason.ts >= since) return { name: s.name, state: "failed", tools: 0, error: reason.text };
		return { name: s.name, state: Date.now() - since < CONNECT_GRACE_MS ? "connecting" : "failed", tools: 0 };
	});
}
