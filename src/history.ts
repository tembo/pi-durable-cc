import type {
	AssistantMessage,
	ImageContent,
	TextContent,
	ToolResultMessage,
	UserMessage,
} from '@earendil-works/pi-ai';
import {
	type ContentBlock,
	createSession,
	type ImportAttachment,
	type Message as SessionMessage,
} from 'cc-session-io';
import { readdir, readFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { ConversationMessage } from './context.js';
import { TOOL_NAME_PREFIX } from './mcp-server.js';
import { CLAUDE_CODE_API } from './models.js';

/** Anthropic requires tool ids to match `^[a-zA-Z0-9_-]+$`; ids from other providers may not. */
export function claudeToolId(id: string) {
	return id.replace(/[^a-zA-Z0-9_-]/g, '_');
}

type UserBlock = Extract<ContentBlock, { type: 'text' | 'image' }>;

export function userBlocks(
	content: string | (TextContent | ImageContent)[]
): UserBlock[] {
	if (typeof content === 'string') {
		return content ? [{ type: 'text', text: content }] : [];
	}
	const blocks: UserBlock[] = [];
	for (const block of content) {
		if (block.type === 'text' && block.text) {
			blocks.push({ type: 'text', text: block.text });
		} else if (block.type === 'image') {
			blocks.push({
				type: 'image',
				source: { type: 'base64', media_type: block.mimeType, data: block.data },
			});
		}
	}
	return blocks;
}

/** A tool result as Claude Code stores it: one text block when it is only text, every block when it carries an image. */
export function toolResultContent(message: ToolResultMessage): UserBlock[] {
	const blocks = userBlocks(message.content);
	if (blocks.length === 0) {
		// Claude Code never sends an empty result, and the API rejects an empty one marked as an error.
		const text = message.isError
			? 'The tool failed with no output.'
			: `(${message.toolName} completed with no output)`;
		return [{ type: 'text', text }];
	}
	return blocks.every((block) => block.type === 'text')
		? [{ type: 'text', text: blocks.map((block) => block.text).join('\n') }]
		: blocks;
}

function userMessage(message: UserMessage): SessionMessage {
	const blocks = userBlocks(message.content);
	return { role: 'user', content: blocks.length > 0 ? blocks : '[empty]' };
}

/** Whether an answer says anything to the user, beyond thinking and tool calls. */
export function hasVisibleText(message: AssistantMessage) {
	return message.content.some((block) => block.type === 'text' && block.text.trim() !== '');
}

/**
 * Pi's conversation as Anthropic messages. A turn's tool results go in one user message right after its tool calls,
 * and a steer that arrived while they ran follows them, as Claude Code orders it: a result anywhere else would no
 * longer pair with its call.
 */
export function toSessionMessages(
	messages: readonly ConversationMessage[]
): SessionMessage[] {
	const converted: SessionMessage[] = [];
	let results: { role: 'user'; content: ContentBlock[] } | undefined;
	let pending = new Set<string>();
	let deferred: SessionMessage[] = [];
	const flush = () => {
		converted.push(...deferred);
		deferred = [];
	};
	for (const message of messages) {
		if (message.role === 'user') {
			if (pending.size > 0) {
				deferred.push(userMessage(message));
			} else {
				results = undefined;
				converted.push(userMessage(message));
			}
			continue;
		}
		if (message.role === 'toolResult') {
			const block: ContentBlock = {
				type: 'tool_result',
				tool_use_id: claudeToolId(message.toolCallId),
				content: toolResultContent(message),
				...(message.isError ? { is_error: true } : {}),
			};
			if (results) {
				results.content.push(block);
			} else {
				results = { role: 'user', content: [block] };
				converted.push(results);
			}
			pending.delete(message.toolCallId);
			if (pending.size === 0) flush();
			continue;
		}
		const blocks: ContentBlock[] = [];
		const calls = new Set<string>();
		for (const block of message.content) {
			if (block.type === 'text' && block.text) {
				blocks.push({ type: 'text', text: block.text });
			} else if (block.type === 'thinking') {
				// Only thinking Claude Code produced can be replayed: Anthropic rejects signatures it did not mint here.
				if (
					message.api === CLAUDE_CODE_API &&
					block.thinkingSignature &&
					!block.redacted
				) {
					blocks.push({
						type: 'thinking',
						thinking: block.thinking,
						signature: block.thinkingSignature,
					});
				}
			} else if (block.type === 'toolCall') {
				calls.add(block.id);
				blocks.push({
					type: 'tool_use',
					id: claudeToolId(block.id),
					name: `${TOOL_NAME_PREFIX}${block.name}`,
					input: block.arguments,
				});
			}
		}
		// Claude Code merges the user messages around an answer without text, so such an answer gets the text it uses itself.
		if (message.stopReason === 'stop' && !hasVisibleText(message)) {
			blocks.push({ type: 'text', text: 'No response requested.' });
		}
		// A turn aborted before anything streamed has no content; leaving it out keeps the replayed prefix unchanged.
		if (blocks.length === 0) continue;
		// Calls that never got a result are stubbed by the pairing repair on import.
		flush();
		results = undefined;
		pending = calls;
		converted.push({ role: 'assistant', content: blocks });
	}
	flush();
	return converted;
}

type Note = ImportAttachment['attachment'];
type ToolResultBlock = Extract<ContentBlock, { type: 'tool_result' }>;

/**
 * The notes Claude Code last wrote about its environment and model, by a fingerprint of everything a process was set up
 * with. They name directories and the shell, so only a process with the same setup, whose notes say the same, gets them.
 */
const learnedNotes = new Map<string, Note[]>();
const MAX_LEARNED_SETUPS = 500;

/**
 * Remember the notes Claude Code wrote into a session. It repeats any note that differs from what it would write now,
 * so they are copied from it rather than made up here. Returns whether the session had them.
 */
export async function learnNotes(configDir: string, setup: string): Promise<boolean> {
	const projects = join(configDir, 'projects');
	const files = (await readdir(projects, { recursive: true })).filter((file) =>
		file.endsWith('.jsonl')
	);
	const latest = new Map<string, Note>();
	for (const file of files) {
		for (const line of (await readFile(join(projects, file), 'utf8')).split('\n')) {
			if (!line.includes('"type":"attachment"')) continue;
			try {
				const { type, attachment } = JSON.parse(line) as { type: string; attachment?: Note };
				if (type === 'attachment' && attachment) latest.set(attachment.type, attachment);
			} catch {
				// Still being written.
			}
		}
	}
	const environment = latest.get('environment');
	const model = latest.get('model');
	if (!environment || !model) return false;
	learnedNotes.delete(setup);
	learnedNotes.set(setup, [environment, model]);
	const [oldest] = learnedNotes.keys();
	if (oldest !== undefined && learnedNotes.size > MAX_LEARNED_SETUPS) learnedNotes.delete(oldest);
	return true;
}

function localDate(timestamp: number) {
	const date = new Date(timestamp);
	const pad = (value: number) => String(value).padStart(2, '0');
	return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

function isPrompt(message: SessionMessage | undefined) {
	return (
		message?.role === 'user' &&
		(typeof message.content === 'string' ||
			message.content.every((block) => block.type !== 'tool_result'))
	);
}

/**
 * Claude Code's notes where a live session has them: environment, model and date after the first prompt, and the new
 * date after the first prompt of a later day. A resumed session without them gets them after its newest prompt instead,
 * which changes the request from there on and loses the prompt cache.
 */
function placeNotes(
	messages: readonly ConversationMessage[],
	converted: readonly SessionMessage[],
	notes: readonly Note[]
): ImportAttachment[] {
	const days = messages.flatMap((message) =>
		message.role === 'user' ? [localDate(message.timestamp)] : []
	);
	const placed: ImportAttachment[] = [];
	let prompts = 0;
	let today: string | undefined;
	converted.forEach((message, afterIndex) => {
		if (!isPrompt(message)) return;
		const date = days[prompts];
		prompts += 1;
		// Prompts in a row went out as one.
		if (date === today || isPrompt(converted[afterIndex + 1])) return;
		const added: Note[] = today
			? [{ type: 'date', date, changed: true }]
			: [...notes, { type: 'date', date }];
		placed.push(...added.map((attachment) => ({ afterIndex, attachment })));
		today = date;
	});
	return placed;
}

/** A tool result written exactly as a live session sends it, key order included: the prompt cache depends on it. */
function liveToolResult({ tool_use_id, content, is_error }: ToolResultBlock): ToolResultBlock {
	if (!is_error) return { tool_use_id, type: 'tool_result', content };
	const [first, ...others] = content;
	const text =
		typeof first === 'object' && first.type === 'text' && others.length === 0
			? first.text
			: content;
	return { type: 'tool_result', content: text, is_error, tool_use_id };
}

/** Write Pi's history as a Claude Code session that a query can resume. Returns the session id. */
export function importHistory(params: {
	messages: readonly ConversationMessage[];
	configDir: string;
	cwd: string;
	modelId: string;
	/** Fingerprint of the process's setup; without one it gets no notes, and Claude Code writes them anew. */
	setup: string | undefined;
}): string {
	const session = createSession({
		projectPath: params.cwd,
		claudeDir: params.configDir,
		cwd: params.cwd,
		model: params.modelId,
	});
	const converted = toSessionMessages(params.messages);
	const notes = params.setup === undefined ? undefined : learnedNotes.get(params.setup);
	// importMessages also repairs tool_use/tool_result pairing, so a turn cut off mid-tool still resumes.
	session.importMessages(converted, {
		attachments: notes ? placeNotes(params.messages, converted, notes) : [],
	});
	for (const { message } of session.messages) {
		if (typeof message.content === 'string') continue;
		message.content = message.content.map((block) =>
			block.type === 'tool_result' ? liveToolResult(block) : block
		);
	}
	session.save();
	return session.sessionId;
}
