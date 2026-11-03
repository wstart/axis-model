// 宿主半边：系统提示词的第一句换成 Axis 的身份。dsh 自己的那句（You are an AI agent powered
// by DeepSeek Harness.）在 cordis.patch.yml 里关掉了；顺序与它相同（-1000），仍在最前
export const inject = ["systemPrompt"];

export function apply(ctx) {
	ctx.systemPrompt.section({
		name: "axis:identity",
		order: -1000,
		text: "You are an AI agent in Axis Model, running on a model served locally on this Mac.",
	});
}
