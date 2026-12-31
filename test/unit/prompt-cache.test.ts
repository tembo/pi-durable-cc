import { once } from 'node:events';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { AssistantMessage, Message, ToolCall } from '@earendil-works/pi-ai';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
	type ClaudeCodeApiOptions,
	claudeCodeApi,
	claudeCodeModels,
} from '../../src/index.js';

// The real Claude Code against a local stand-in for the Messages API: what it sends decides what the prompt cache hits.

interface ApiRequest {
	system: unknown;
	messages: { role: string; content: string | Record<string, unknown>[] }[];
}

type Answer = { text: string } | { tool: string };

const DAY = 24 * 60 * 60 * 1000;
const model = claudeCodeModels().find(({ id }) => id === 'claude-opus-5-5')!;
let directory: string;
let server: Server;
let requests: ApiRequest[];
let answers: Answer[];
let mainConversation: Message[];

function events(answer: Answer, id: string) {
	const block =
		'text' in answer
			? { type: 'text', text: '' }
			: { type: 'tool_use', id: `toolu_${id}`, name: `mcp__pi__${answer.tool}`, input: {} };
	const delta =
		'text' in answer
			? { type: 'text_delta', text: answer.text }
			: { type: 'input_json_delta', partial_json: '{}' };
	const usage = { input_tokens: 1, output_tokens: 1 };
	return [
		{
			type: 'message_start',
			message: { id, type: 'message', role: 'assistant', model: model.id, content: [], usage },
		},
		{ type: 'content_block_start', index: 0, content_block: block },
		{ type: 'content_block_delta', index: 0, delta },
		{ type: 'content_block_stop', index: 0 },
		{
			type: 'message_delta',
			delta: { stop_reason: 'text' in answer ? 'end_turn' : 'tool_use', stop_sequence: null },
			usage,
		},
		{ type: 'message_stop' },
	]
		.map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`)
		.join('');
}

beforeEach(async () => {
	directory = await mkdtemp(join(tmpdir(), 'pdcc-test-'));
	requests = [];
	answers = [];
	mainConversation = [
		{
			role: 'system',
			content: 'You are a test.',
			toolsAdded: [
				{ name: 'look', description: 'Look.', parameters: { type: 'object', properties: {} } },
			],
			timestamp: 0,
		} as unknown as Message,
	];
	server = createServer(async (request, response) => {
		let body = '';
		for await (const chunk of request) body += chunk;
		if (!request.url?.startsWith('/v1/messages?') && request.url !== '/v1/messages') {
			response.writeHead(404).end();
			return;
		}
		requests.push(JSON.parse(body) as ApiRequest);
		response.writeHead(200, { 'content-type': 'text/event-stream' });
		response.end(events(answers.shift() ?? { text: 'done' }, `msg_${requests.length}`));
	}).listen(0, '127.0.0.1');
	await once(server, 'listening');
});

afterEach(async () => {
	server.closeAllConnections();
	server.close();
	await rm(directory, { recursive: true, force: true });
});

function start({ env, queryOptions }: ClaudeCodeApiOptions = {}) {
	const { port } = server.address() as AddressInfo;
	return claudeCodeApi({
		tmpDir: directory,
		env: { ANTHROPIC_BASE_URL: `http://127.0.0.1:${port}`, ...env },
		queryOptions,
	});
}

/** One user turn with its tool calls answered; the second tool call of a conversation fails. */
async function turn(
	api: ReturnType<typeof start>,
	text: string,
	timestamp = Date.now(),
	conversation = mainConversation
) {
	conversation.push({ role: 'user', content: [{ type: 'text', text }], timestamp });
	let answer: AssistantMessage;
	do {
		answer = await api
			.streamSimple(model, { messages: conversation } as never, {
				apiKey: 'sk-ant-api03-test',
				sessionId: 'conversation',
			})
			.result();
		conversation.push(answer);
		const calls = answer.content.filter((block): block is ToolCall => block.type === 'toolCall');
		for (const call of calls) {
			conversation.push({
				role: 'toolResult',
				toolCallId: call.id,
				toolName: call.name,
				content: [{ type: 'text', text: 'seen' }],
				isError: conversation.some((message) => message.role === 'toolResult'),
				timestamp,
			});
		}
	} while (answer.stopReason === 'toolUse');
	expect(answer.stopReason).toBe('stop');
}

/** What the prompt cache matches on: the content in order, without the cache markers themselves. */
function cached(request: ApiRequest) {
	return request.messages.flatMap(({ role, content }) =>
		(typeof content === 'string' ? [{ type: 'text', text: content }] : content).map(
			({ cache_control: _marker, ...block }) => `${role} ${JSON.stringify(block)}`
		)
	);
}

function expectEachToExtendTheLast(sent: ApiRequest[]) {
	for (const [index, request] of sent.slice(1).entries()) {
		const before = cached(sent[index]!);
		expect(cached(request).slice(0, before.length)).toEqual(before);
	}
}

describe('prompt cache', () => {
	it('sends the same conversation after a restart as before it', async () => {
		answers = [{ tool: 'look' }, { tool: 'look' }];
		for (const text of ['one', 'two', 'three']) {
			const api = start();
			await turn(api, text);
			await api.close();
		}
		expect(requests).toHaveLength(5);
		expectEachToExtendTheLast(requests);
	}, 30_000);

	it('keeps matching across restarts when the conversation spans days', async () => {
		const now = Date.now();
		const turns = [
			['two days ago', now - 2 * DAY],
			['yesterday', now - DAY],
			['today', now],
			['later', now],
		] as const;
		for (const [text, timestamp] of turns) {
			const api = start();
			await turn(api, text, timestamp);
			await api.close();
		}
		// Claude Code dates what it sends now, so only the turns really sent today can match.
		expectEachToExtendTheLast(requests.slice(2));
	}, 30_000);

	it('asks the model once when it answers without text, and keeps matching afterwards', async () => {
		answers = [{ text: 'hello' }, { text: '' }, { text: '' }];
		const api = start();
		for (const text of ['one', 'two', 'three', 'four']) await turn(api, text);
		await api.close();
		expect(requests).toHaveLength(4);
		expectEachToExtendTheLast(requests);
	}, 30_000);

	it("keeps another conversation's directories and shell out when both restart at once", async () => {
		const setups = ['bash', 'zsh'].map((shell) => ({
			shell,
			project: join(directory, `${shell}-project`),
			conversation: [...mainConversation],
		}));
		await Promise.all(setups.map(({ project }) => mkdir(project)));
		for (const text of ['one', 'two', 'three']) {
			await Promise.all(
				setups.map(async ({ shell, project, conversation }) => {
					const api = start({
						env: { SHELL: `/bin/${shell}` },
						queryOptions: { additionalDirectories: [project] },
					});
					await turn(api, `${text} in ${shell}`, Date.now(), conversation);
					await api.close();
				})
			);
		}
		const [bash, zsh] = setups.map(({ shell }) =>
			requests.filter((request) => cached(request)[0]?.includes(`one in ${shell}`))
		) as [ApiRequest[], ApiRequest[]];
		// How Claude Code names a shell depends on the machine, so a restart is compared with the request before it.
		const shells = (request: ApiRequest) => JSON.stringify(request).match(/Shell: [^\\]+/g);
		expect(shells(bash[0]!)).not.toEqual(shells(zsh[0]!));
		for (const [sent, own, other] of [
			[bash, setups[0]!, setups[1]!],
			[zsh, setups[1]!, setups[0]!],
		] as const) {
			expect(sent).toHaveLength(3);
			for (const request of sent) {
				expect(JSON.stringify(request)).toContain(own.project);
				expect(JSON.stringify(request)).not.toContain(other.project);
				expect(shells(request)).toEqual(shells(sent[0]!));
			}
			expectEachToExtendTheLast(sent);
		}
	}, 30_000);

	it('copies no notes when two setups cannot be told apart', async () => {
		for (const [text, name] of [['one', 'first'], ['two', 'second']] as const) {
			const project = join(directory, name);
			await mkdir(project);
			const api = start({
				queryOptions: { additionalDirectories: [project], stderr: () => undefined },
			});
			await turn(api, text);
			await api.close();
		}
		expect(JSON.stringify(requests.at(-1))).not.toContain(join(directory, 'first'));
	}, 30_000);
});
