/**
 * vibe-plugin-ai-openrouter
 *
 * OpenRouter AI agent provider for VibeControls Agent.
 * Implements the AIAgentProvider interface in SDK-only mode.
 *
 * OpenRouter ships an SDK (`@openrouter/sdk`) but no first-party CLI, so this
 * plugin exposes a single `sdk` mode. Auth is read from the
 * `OPENROUTER_API_KEY` env var or from agent configuration via host services.
 *
 * Models are fetched live from `https://openrouter.ai/api/v1/models` (cached
 * for 1 hour) and mapped into the AIModelInfo shape.
 */

import { readFileSync } from "node:fs";
import { Elysia } from "elysia";
import type {
  HostServices,
  VibePlugin,
  ProfileContext,
} from "@vibecontrols/plugin-sdk";
import {
  BoundLogger,
  ProviderRegistry,
  TelemetryEmitter,
  createLifecycleHooks,
} from "@vibecontrols/plugin-sdk";

// ── AI Provider Contract Types ──────────────────────────────────────────
// (provider-specific contract — kept inline; not part of the SDK surface)

type ProviderMode = "sdk" | "cli";

interface AIModelInfo {
  id: string;
  name: string;
  provider: string;
  contextWindow: number;
  maxOutputTokens: number;
  supportsVision: boolean;
  supportsStreaming: boolean;
  inputPricePerMToken: number;
  outputPricePerMToken: number;
}

interface AIProviderCapabilities {
  streaming: boolean;
  vision: boolean;
  fileAttachments: boolean;
  toolUse: boolean;
  mcpSupport: boolean;
  voiceMode: boolean;
  cancelSupport: boolean;
  modelListing: boolean;
}

interface AIFileAttachment {
  filename: string;
  mimeType: string;
  content: Buffer | string;
  size: number;
}

type AISessionStatus =
  "active" | "idle" | "processing" | "error" | "terminated";
type AILogType =
  "input" | "output" | "thinking" | "event" | "error" | "metadata";

interface AISessionConfig {
  name: string;
  agentType: string;
  model?: string;
  maxTokens?: number;
  temperature?: number;
  systemPrompt?: string;
  workingDirectory?: string;
  providerConfig?: Record<string, unknown>;
}

interface AISession {
  id: string;
  name: string;
  status: AISessionStatus;
  agentType: string;
  provider: string;
  config: AISessionConfig;
  stats: AIUsageStats;
  createdAt: string;
  updatedAt: string;
}

interface AIContext {
  id: string;
  type: string;
  content: string;
  metadata?: Record<string, unknown>;
}

interface AIResponse {
  content: string;
  model: string;
  inputTokens: number;
  outputTokens: number;
  thinkingSteps?: string[];
  durationMs: number;
  metadata?: Record<string, unknown>;
}

interface AIStreamChunk {
  type: "text" | "thinking" | "error" | "done";
  content: string;
  tokensUsed?: number;
}

interface AILog {
  id: string;
  sessionId: string;
  type: AILogType;
  content: string;
  tokenCount?: number;
  model?: string;
  durationMs?: number;
  agentMetadata?: Record<string, unknown>;
  createdAt: string;
}

interface AILogFilter {
  types?: AILogType[];
  startDate?: string;
  endDate?: string;
  search?: string;
  limit?: number;
  offset?: number;
}

interface AIUsageStats {
  inputTokens: number;
  outputTokens: number;
  requestCount: number;
  estimatedCostUsd: number;
  modelBreakdown?: Record<
    string,
    { inputTokens: number; outputTokens: number; requestCount: number }
  >;
}

interface AIAgentProvider {
  readonly name: string;
  createSession(config: AISessionConfig): Promise<AISession>;
  sendPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
  ): Promise<AIResponse>;
  streamPrompt?(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
    onChunk?: (chunk: AIStreamChunk) => void,
  ): Promise<AIResponse>;
  getSessionLogs(sessionId: string, filter?: AILogFilter): Promise<AILog[]>;
  getUsageStats(sessionId: string): Promise<AIUsageStats>;
  configureSession(
    sessionId: string,
    config: Partial<AISessionConfig>,
  ): Promise<void>;
  destroySession(sessionId: string): Promise<void>;
  listSessions(): Promise<AISession[]>;
  getSessionStatus(sessionId: string): Promise<AISessionStatus>;
  healthCheck(): Promise<{ ok: boolean; message?: string }>;
  listModels?(): Promise<AIModelInfo[]>;
  cancelRequest?(sessionId: string): Promise<void>;
  getCapabilities?(): AIProviderCapabilities;
  attachFiles?(sessionId: string, files: AIFileAttachment[]): Promise<void>;
  getMode?(): ProviderMode;
  setMode?(mode: ProviderMode): void;
  getCliLaunchSpec(): {
    binary: string;
    baseArgs?: string[];
    env?: Record<string, string>;
  } | null;
  sdkOneShot(opts: {
    prompt: string;
    model?: string;
    maxTokens?: number;
    extras?: Record<string, unknown>;
  }): Promise<{ text: string; usage?: unknown }>;
}

// Log ingester interface (from ai plugin's service registry)
interface LogIngester {
  append(input: {
    sessionId: string;
    type: AILogType;
    content: string;
    tokenCount?: number;
    model?: string;
    durationMs?: number;
    agentMetadata?: Record<string, unknown>;
  }): unknown;
}

// ── Provider Adapter Interface ──────────────────────────────────────────

interface ProviderAdapter {
  readonly mode: ProviderMode;

  sendPrompt(
    prompt: string,
    config: AISessionConfig,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }>;

  streamPrompt(
    prompt: string,
    config: AISessionConfig,
    onChunk: (chunk: AIStreamChunk) => void,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }>;

  healthCheck(): Promise<{ ok: boolean; message?: string }>;
}

// ── Constants ───────────────────────────────────────────────────────────

const PROVIDER_NAME = "openrouter";
const DISPLAY_NAME = "OpenRouter";
const DEFAULT_MODEL = "openai/gpt-4o-mini";
const API_PREFIX = `/api/ai-${PROVIDER_NAME}`;
const SUPPORTED_MODES: ProviderMode[] = ["sdk"];
const OPENROUTER_API_BASE = "https://openrouter.ai/api/v1";
const MODELS_CACHE_TTL_MS = 60 * 60 * 1000; // 1 hour

// ── Models cache (1 hour, in-memory) ─────────────────────────────────────

interface OpenRouterApiModel {
  id: string;
  name?: string;
  context_length?: number;
  top_provider?: { max_completion_tokens?: number | null } | null;
  architecture?: { input_modalities?: string[] | null } | null;
  pricing?: { prompt?: string | null; completion?: string | null } | null;
}

interface ModelsCacheEntry {
  fetchedAt: number;
  models: AIModelInfo[];
}

let modelsCache: ModelsCacheEntry | null = null;

/** Forget the cached model list, so the next request reads it again. */
export function clearModelsCache(): void {
  modelsCache = null;
}

function mapApiModelToInfo(m: OpenRouterApiModel): AIModelInfo {
  const inputPriceUsdPerToken = parseFloat(m.pricing?.prompt ?? "0") || 0;
  const outputPriceUsdPerToken = parseFloat(m.pricing?.completion ?? "0") || 0;
  const inputModalities = m.architecture?.input_modalities ?? [];
  return {
    id: m.id,
    name: m.name || m.id,
    provider: PROVIDER_NAME,
    contextWindow: m.context_length ?? 0,
    maxOutputTokens: m.top_provider?.max_completion_tokens ?? 0,
    supportsVision: inputModalities.includes("image"),
    supportsStreaming: true,
    // OpenRouter prices are USD per token; convert to per-million.
    inputPricePerMToken: inputPriceUsdPerToken * 1_000_000,
    outputPricePerMToken: outputPriceUsdPerToken * 1_000_000,
  };
}

async function fetchOpenRouterModels(): Promise<AIModelInfo[]> {
  const now = Date.now();
  if (modelsCache && now - modelsCache.fetchedAt < MODELS_CACHE_TTL_MS) {
    return modelsCache.models;
  }
  const res = await fetch(`${OPENROUTER_API_BASE}/models`);
  if (!res.ok) {
    throw new Error(
      `Failed to fetch OpenRouter models: HTTP ${res.status} ${res.statusText}`,
    );
  }
  const json = (await res.json()) as { data?: OpenRouterApiModel[] };
  const models = (json.data ?? []).map(mapApiModelToInfo);
  modelsCache = { fetchedAt: now, models };
  return models;
}

// ── Reply length ────────────────────────────────────────────────────────

/**
 * Output tokens a reply may use when the session sets no limit. It was 4096,
 * which cut long answers mid-word and left reasoning models no room for the
 * answer after their reasoning (BOFF-36504). It is capped by the model's own
 * output limit and by what is left of its context window.
 */
export const DEFAULT_MAX_TOKENS = 16_384;

/** The limit when the model's own limits are unknown (not in the model list). */
export const FALLBACK_MAX_TOKENS = 4_096;

/** Never ask for fewer output tokens than this when the context is nearly full. */
const MIN_MAX_TOKENS = 1_024;

/** Longest wait for the model list before the fallback limit is used. */
const MODEL_LIMITS_WAIT_MS = 3_000;

/**
 * The output limit for a request that names none: `DEFAULT_MAX_TOKENS`,
 * within the model's own output limit and the room its context window has
 * left after the prompt (estimated at three characters per token). The model
 * list is cached for an hour; when it cannot be read in time the old safe
 * limit of 4096 is used.
 */
export async function defaultMaxTokens(
  model: string,
  promptChars: number,
): Promise<number> {
  let models: AIModelInfo[];
  try {
    let timer: ReturnType<typeof setTimeout> | undefined;
    models = await Promise.race([
      fetchOpenRouterModels(),
      new Promise<never>((_resolve, reject) => {
        timer = setTimeout(
          () => reject(new Error("model list timeout")),
          MODEL_LIMITS_WAIT_MS,
        );
      }),
    ]).finally(() => clearTimeout(timer));
  } catch {
    return FALLBACK_MAX_TOKENS;
  }
  const info = models.find((m) => m.id === model);
  if (!info) return FALLBACK_MAX_TOKENS;
  let limit = DEFAULT_MAX_TOKENS;
  if (info.maxOutputTokens > 0) limit = Math.min(limit, info.maxOutputTokens);
  if (info.contextWindow > 0) {
    const room = info.contextWindow - Math.ceil(promptChars / 3) - 256;
    limit = Math.min(limit, Math.max(MIN_MAX_TOKENS, room));
  }
  return limit;
}

/** The note added to a reply that stopped at the length limit. */
export function lengthLimitNote(maxTokens: number): string {
  return `\n\n[The reply stopped at the length limit of ${maxTokens} tokens. Send "continue" to get the rest, or raise the session's token limit.]`;
}

interface ReplyOutcome {
  /** Text appended to the reply (the length-limit note), or "". */
  note: string;
  /** Turn metadata: why the model stopped, and whether the reply was cut. */
  metadata: Record<string, unknown>;
}

/**
 * A reply without answer text. It still carries the tokens OpenRouter
 * reported, because the request was billed: the session's usage counts them
 * (BOFF-36504).
 */
export class OpenRouterEmptyReplyError extends Error {
  readonly inputTokens: number;
  readonly outputTokens: number;
  constructor(message: string, inputTokens: number, outputTokens: number) {
    super(message);
    this.name = "OpenRouterEmptyReplyError";
    this.inputTokens = inputTokens;
    this.outputTokens = outputTokens;
  }
}

/**
 * Judge a finished reply (BOFF-36504). A reply cut at the length limit gets
 * a note and `truncated: true`; a reply without any answer text is an error
 * that names the cause, never an empty "completed" reply. A reasoning model
 * can spend the whole limit on reasoning and write no answer at all.
 */
export function replyOutcome(input: {
  model: string;
  text: string;
  finishReason: string | null | undefined;
  hadReasoning: boolean;
  maxTokens: number;
  inputTokens?: number;
  outputTokens?: number;
}): ReplyOutcome {
  const { model, text, finishReason, hadReasoning, maxTokens } = input;
  const cut = finishReason === "length";
  if (!text.trim()) {
    let message: string;
    if (hadReasoning || cut) {
      message = `${model} spent the whole limit of ${maxTokens} output tokens on ${hadReasoning ? "reasoning" : "the reply"} and wrote no answer. Next step: raise the session's token limit, or choose a model without reasoning, then send the message again.`;
    } else if (finishReason === "content_filter") {
      message = `${model} returned no answer: the provider's content filter stopped it. Next step: rephrase the message, or choose another model.`;
    } else {
      message = `${model} returned an empty reply${finishReason ? ` (finish reason: ${finishReason})` : ""}. Next step: send the message again, or choose another model.`;
    }
    throw new OpenRouterEmptyReplyError(
      `${DISPLAY_NAME}: ${message}`,
      input.inputTokens ?? 0,
      input.outputTokens ?? 0,
    );
  }
  return {
    note: cut ? lengthLimitNote(maxTokens) : "",
    metadata: {
      ...(finishReason ? { finishReason } : {}),
      ...(cut ? { truncated: true, maxTokens } : {}),
    },
  };
}

// ── SDK Adapter ─────────────────────────────────────────────────────────

interface OpenRouterChatChoice {
  message?: { content?: string | null; reasoning?: string | null } | null;
  finishReason?: string | null;
}
interface OpenRouterChatResult {
  choices: OpenRouterChatChoice[];
  model: string;
  usage?: {
    promptTokens?: number | null;
    completionTokens?: number | null;
  } | null;
}
interface OpenRouterStreamChoice {
  delta?: { content?: string | null; reasoning?: string | null } | null;
  finishReason?: string | null;
}
interface OpenRouterStreamChunk {
  choices: OpenRouterStreamChoice[];
  model?: string;
  usage?: {
    promptTokens?: number | null;
    completionTokens?: number | null;
  } | null;
}

interface OpenRouterClient {
  chat: {
    send(
      request: {
        chatRequest: {
          model: string;
          messages: Array<{ role: string; content: string }>;
          maxTokens?: number;
          temperature?: number;
          stream?: boolean;
        };
      },
      options?: { signal?: AbortSignal },
    ): Promise<OpenRouterChatResult | AsyncIterable<OpenRouterStreamChunk>>;
  };
}

type OpenRouterAuthResolver = () => Promise<string | undefined>;

/** Where a key comes from; named in refusal messages (BOFF-25808). */
const KEY_STEP =
  "Give the agent a valid OpenRouter API key (OPENROUTER_API_KEY, from https://openrouter.ai/keys), then send the message again.";

/**
 * OpenRouter answers a wrong key with short texts such as "User not found."
 * or "No auth credentials found", which the app showed as they were. Turn
 * refusals into a message that names the cause and the next step
 * (BOFF-25808). Other errors pass through unchanged.
 */
export function describeOpenRouterError(err: unknown): unknown {
  const status =
    err !== null &&
    typeof err === "object" &&
    typeof (err as { statusCode?: unknown }).statusCode === "number"
      ? (err as { statusCode: number }).statusCode
      : undefined;
  const raw = err instanceof Error ? err.message : String(err);
  let text: string | undefined;
  if (
    status === 401 ||
    /User not found|No auth credentials|invalid (api )?key|Missing Authentication/i.test(
      raw,
    )
  ) {
    text = `OpenRouter refused the API key (${status ?? 401}: ${raw}). Next step: ${KEY_STEP}`;
  } else if (status === 403) {
    text = `OpenRouter refused this request for the key (403: ${raw}). Next step: check the key's limits and allowed models at https://openrouter.ai/keys, or pick another model.`;
  } else if (status === 402 && affordableMaxTokens(err) !== undefined) {
    text = `The OpenRouter credits do not cover a reply of this length (402: ${raw}). Next step: add credits at https://openrouter.ai/settings/credits, lower the session's token limit, or pick a free model.`;
  } else if (status === 402) {
    text = `The OpenRouter account has no credits left for this model (402: ${raw}). Next step: add credits at https://openrouter.ai/settings/credits, or pick a free model.`;
  }
  if (!text) return err;
  const described = new Error(text, { cause: err });
  described.name = "OpenRouterRequestError";
  return described;
}

/** Fewest output tokens worth a retry when the credits cover only a few. */
const MIN_AFFORDABLE_TOKENS = 256;

/**
 * The output tokens the key's credits still cover, read from OpenRouter's
 * 402 answer ("This request requires more credits, or fewer max_tokens. You
 * requested up to 16384 tokens, but can only afford 3000."), or undefined
 * for any other error. OpenRouter reserves credits for the whole output
 * limit before it answers, so a higher default limit must not turn a request
 * that the credits cover into a refusal (BOFF-36504).
 */
export function affordableMaxTokens(err: unknown): number | undefined {
  const status =
    err !== null &&
    typeof err === "object" &&
    typeof (err as { statusCode?: unknown }).statusCode === "number"
      ? (err as { statusCode: number }).statusCode
      : undefined;
  if (status !== 402) return undefined;
  const raw = err instanceof Error ? err.message : String(err);
  const match = /can only afford (\d+)/i.exec(raw);
  return match ? Number(match[1]) : undefined;
}

/**
 * The lower limit to try once more with, when the request used the default
 * limit (not one the session set) and the credits cover at least
 * MIN_AFFORDABLE_TOKENS; otherwise undefined.
 */
function retryLimit(
  err: unknown,
  maxTokens: number,
  sessionLimit: boolean,
): number | undefined {
  if (sessionLimit) return undefined;
  const afford = affordableMaxTokens(err);
  if (afford === undefined) return undefined;
  if (afford >= maxTokens || afford < MIN_AFFORDABLE_TOKENS) return undefined;
  return afford;
}

class OpenRouterSdkAdapter implements ProviderAdapter {
  readonly mode: ProviderMode = "sdk";
  private client: OpenRouterClient | null = null;
  private resolveAuth: OpenRouterAuthResolver;

  constructor(resolveAuth: OpenRouterAuthResolver) {
    this.resolveAuth = resolveAuth;
  }

  private async getClient(): Promise<OpenRouterClient> {
    if (this.client) return this.client;

    const apiKey = await this.resolveAuth();
    if (!apiKey) {
      throw new Error(
        "OpenRouter SDK auth is not configured. Set OPENROUTER_API_KEY, " +
          "or store it in agent config (e.g. POST /api/config { key: " +
          "'OPENROUTER_API_KEY', value: '...' }).",
      );
    }

    let mod: unknown;
    try {
      mod = await import("@openrouter/sdk");
    } catch {
      throw new Error(
        "Failed to load @openrouter/sdk. Install it with: bun add @openrouter/sdk",
      );
    }

    const m = mod as { OpenRouter?: unknown; default?: unknown };
    const Ctor = (m.OpenRouter ?? m.default) as
      (new (opts: { apiKey: string }) => OpenRouterClient) | undefined;
    if (!Ctor) {
      throw new Error(
        "@openrouter/sdk did not expose an OpenRouter constructor",
      );
    }
    this.client = new Ctor({ apiKey });
    return this.client;
  }

  private buildMessages(
    prompt: string,
    config: AISessionConfig,
  ): Array<{ role: string; content: string }> {
    const messages: Array<{ role: string; content: string }> = [];
    if (config.systemPrompt) {
      messages.push({ role: "system", content: config.systemPrompt });
    }
    messages.push({ role: "user", content: prompt });
    return messages;
  }

  async sendPrompt(
    prompt: string,
    config: AISessionConfig,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }> {
    const client = await this.getClient();
    const startTime = Date.now();
    const model = config.model || DEFAULT_MODEL;
    let maxTokens =
      config.maxTokens ??
      (await defaultMaxTokens(
        model,
        prompt.length + (config.systemPrompt?.length ?? 0),
      ));
    const send = (limit: number) =>
      client.chat.send(
        {
          chatRequest: {
            model,
            messages: this.buildMessages(prompt, config),
            maxTokens: limit,
            ...(config.temperature !== undefined
              ? { temperature: config.temperature }
              : {}),
            stream: false,
          },
        },
        signal ? { signal } : undefined,
      ) as Promise<OpenRouterChatResult>;

    let result: OpenRouterChatResult;
    try {
      result = await send(maxTokens);
    } catch (err) {
      // The credits cover fewer tokens than the default limit: ask once more
      // with what they cover, as the old 4096 default would have done.
      const lower = retryLimit(err, maxTokens, config.maxTokens !== undefined);
      if (lower === undefined) throw describeOpenRouterError(err);
      maxTokens = lower;
      try {
        result = await send(maxTokens);
      } catch (retryErr) {
        throw describeOpenRouterError(retryErr);
      }
    }

    const durationMs = Date.now() - startTime;
    const text = result.choices.map((c) => c.message?.content ?? "").join("");
    const outcome = replyOutcome({
      model: result.model || model,
      text,
      finishReason: result.choices.find((c) => c.finishReason)?.finishReason,
      hadReasoning: result.choices.some((c) => Boolean(c.message?.reasoning)),
      maxTokens,
      inputTokens: result.usage?.promptTokens ?? 0,
      outputTokens: result.usage?.completionTokens ?? 0,
    });

    return {
      content: text + outcome.note,
      model: result.model,
      inputTokens: result.usage?.promptTokens ?? 0,
      outputTokens: result.usage?.completionTokens ?? 0,
      durationMs,
      metadata: { provider: PROVIDER_NAME, mode: "sdk", ...outcome.metadata },
    };
  }

  async streamPrompt(
    prompt: string,
    config: AISessionConfig,
    onChunk: (chunk: AIStreamChunk) => void,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }> {
    const client = await this.getClient();
    const startTime = Date.now();
    const model = config.model || DEFAULT_MODEL;
    let maxTokens =
      config.maxTokens ??
      (await defaultMaxTokens(
        model,
        prompt.length + (config.systemPrompt?.length ?? 0),
      ));
    const send = (limit: number) =>
      client.chat.send(
        {
          chatRequest: {
            model,
            messages: this.buildMessages(prompt, config),
            maxTokens: limit,
            ...(config.temperature !== undefined
              ? { temperature: config.temperature }
              : {}),
            stream: true,
          },
        },
        signal ? { signal } : undefined,
      ) as Promise<AsyncIterable<OpenRouterStreamChunk>>;

    let stream: AsyncIterable<OpenRouterStreamChunk>;
    try {
      try {
        stream = await send(maxTokens);
      } catch (err) {
        // Refused before any text was streamed: retry once with what the
        // credits cover (see sendPrompt).
        const lower = retryLimit(
          err,
          maxTokens,
          config.maxTokens !== undefined,
        );
        if (lower === undefined) throw err;
        maxTokens = lower;
        stream = await send(maxTokens);
      }
    } catch (err) {
      const described = describeOpenRouterError(err);
      onChunk({
        type: "error",
        content:
          described instanceof Error ? described.message : "stream error",
      });
      throw described;
    }

    let fullContent = "";
    let resolvedModel = model;
    let inputTokens = 0;
    let outputTokens = 0;
    let finishReason: string | null | undefined;
    let hadReasoning = false;

    try {
      for await (const chunk of stream) {
        // Chunks that were already read when the request was stopped are
        // not shown: no text arrives after Stop (BOFF-36286).
        signal?.throwIfAborted();
        if (chunk.model) resolvedModel = chunk.model;
        if (chunk.usage) {
          inputTokens = chunk.usage.promptTokens ?? inputTokens;
          outputTokens = chunk.usage.completionTokens ?? outputTokens;
        }
        for (const choice of chunk.choices ?? []) {
          if (choice.finishReason) finishReason = choice.finishReason;
          if (choice.delta?.reasoning) hadReasoning = true;
          const piece = choice.delta?.content ?? "";
          if (piece) {
            fullContent += piece;
            onChunk({ type: "text", content: piece });
          }
        }
      }
    } catch (err) {
      const described = describeOpenRouterError(err);
      onChunk({
        type: "error",
        content:
          described instanceof Error ? described.message : "stream error",
      });
      throw described;
    }

    let outcome: ReplyOutcome;
    try {
      outcome = replyOutcome({
        model: resolvedModel,
        text: fullContent,
        finishReason,
        hadReasoning,
        maxTokens,
        inputTokens,
        outputTokens,
      });
    } catch (err) {
      onChunk({
        type: "error",
        content: err instanceof Error ? err.message : String(err),
      });
      throw err;
    }
    if (outcome.note) {
      fullContent += outcome.note;
      onChunk({ type: "text", content: outcome.note });
    }
    onChunk({ type: "done", content: "" });
    const durationMs = Date.now() - startTime;

    return {
      content: fullContent,
      model: resolvedModel,
      inputTokens,
      outputTokens,
      durationMs,
      metadata: { provider: PROVIDER_NAME, mode: "sdk", ...outcome.metadata },
    };
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    try {
      await this.getClient();
      return {
        ok: true,
        message: `${DISPLAY_NAME} SDK ready (API key configured)`,
      };
    } catch (err) {
      return {
        ok: false,
        message:
          err instanceof Error ? err.message : "SDK initialization failed",
      };
    }
  }
}

// ── Provider Implementation ─────────────────────────────────────────────

interface ManagedSession {
  id: string;
  config: AISessionConfig;
  status: AISessionStatus;
  stats: AIUsageStats;
  abortController: AbortController | null;
  files: AIFileAttachment[];
  createdAt: string;
  updatedAt: string;
}

class OpenRouterProvider implements AIAgentProvider {
  readonly name = PROVIDER_NAME;
  private sessions = new Map<string, ManagedSession>();
  private logIngester: LogIngester | null = null;
  private hostServices: HostServices | null = null;
  private logger: BoundLogger | null = null;
  private adapter: ProviderAdapter | null = null;
  private cachedApiKey: string | undefined;

  setHostServices(hs: HostServices): void {
    this.hostServices = hs;
    this.logger = new BoundLogger(hs.logger, `${PROVIDER_NAME}-provider`);
    const registry = new ProviderRegistry(hs);
    this.logIngester =
      registry.getProvider<LogIngester>("ai", "log-ingester") ?? null;

    void Promise.resolve(hs.getConfig?.("OPENROUTER_API_KEY"))
      .then((apiKey) => {
        const trimmed = apiKey?.trim();
        if (trimmed) this.cachedApiKey = trimmed;
      })
      .catch(() => {});
  }

  /** Ends every session of this profile; one failing session does not stop the rest. */
  async destroyAllSessions(): Promise<void> {
    await Promise.all(
      Array.from(this.sessions.keys()).map((id) =>
        this.destroySession(id).catch(() => {}),
      ),
    );
  }

  /** Drops every per-profile reference so a stopped profile keeps nothing in memory. */
  dispose(): void {
    // A request still running when the plugin stops or reloads is aborted,
    // so OpenRouter stops writing, and charging the key for, an answer
    // nobody receives (BOFF-36286).
    for (const session of this.sessions.values()) {
      session.abortController?.abort();
      session.abortController = null;
    }
    this.sessions.clear();
    this.cachedApiKey = undefined;
    this.adapter = null;
    this.hostServices = null;
    this.logIngester = null;
    this.logger = null;
  }

  getSupportedModes(): ProviderMode[] {
    return [...SUPPORTED_MODES];
  }

  getDisplayName(): string {
    return DISPLAY_NAME;
  }

  getPrereqApiPrefix(): string {
    return API_PREFIX;
  }

  private async resolveAuth(): Promise<string | undefined> {
    const envApiKey = process.env["OPENROUTER_API_KEY"]?.trim();
    if (envApiKey) return envApiKey;
    if (this.cachedApiKey) return this.cachedApiKey;

    if (this.hostServices?.getConfig) {
      try {
        const apiKey = (
          await this.hostServices.getConfig("OPENROUTER_API_KEY")
        )?.trim();
        if (apiKey) {
          this.cachedApiKey = apiKey;
          return apiKey;
        }
      } catch {
        return undefined;
      }
    }
    return undefined;
  }

  // ── Mode Management ──────────────────────────────────────────────────

  getMode(): ProviderMode {
    return "sdk";
  }

  setMode(mode: ProviderMode): void {
    if (mode !== "sdk") {
      throw new Error(`${DISPLAY_NAME} only supports sdk mode`);
    }
  }

  private getAdapter(): ProviderAdapter {
    if (this.adapter) return this.adapter;
    this.adapter = new OpenRouterSdkAdapter(() => this.resolveAuth());
    this.log("info", `Adapter initialized in sdk mode`);
    return this.adapter;
  }

  // ── Session Management ───────────────────────────────────────────────

  async createSession(config: AISessionConfig): Promise<AISession> {
    const id =
      (config.providerConfig?.["sessionId"] as string) || crypto.randomUUID();
    const now = new Date().toISOString();

    const existing = this.sessions.get(id);
    if (existing) {
      existing.status = "active";
      existing.updatedAt = now;
      return this.toAISession(existing);
    }

    const session: ManagedSession = {
      id,
      config,
      status: "active",
      stats: {
        inputTokens: 0,
        outputTokens: 0,
        requestCount: 0,
        estimatedCostUsd: 0,
      },
      abortController: null,
      files: [],
      createdAt: now,
      updatedAt: now,
    };

    this.sessions.set(id, session);
    this.log("info", `Session created: ${id} (${config.name})`);

    return this.toAISession(session);
  }

  async sendPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
  ): Promise<AIResponse> {
    const session = this.getSession(sessionId);
    session.status = "processing";
    session.updatedAt = new Date().toISOString();

    const abortController = new AbortController();
    session.abortController = abortController;

    const fullPrompt = this.buildFullPrompt(prompt, context, session.files);

    this.logIngester?.append({
      sessionId,
      type: "input",
      content: prompt,
    });

    try {
      const adapter = this.getAdapter();
      const result = await adapter.sendPrompt(
        fullPrompt,
        session.config,
        abortController.signal,
      );

      await this.updateSessionStats(
        session,
        result.inputTokens,
        result.outputTokens,
      );

      this.logIngester?.append({
        sessionId,
        type: "output",
        content: result.content,
        tokenCount: result.outputTokens,
        model: result.model,
        durationMs: result.durationMs,
      });

      return {
        content: result.content,
        model: result.model,
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        durationMs: result.durationMs,
        metadata: result.metadata,
      };
    } catch (err) {
      // A reply without answer text was still billed: count its tokens.
      // (First, because counting marks the session active again.)
      if (err instanceof OpenRouterEmptyReplyError) {
        await this.updateSessionStats(
          session,
          err.inputTokens,
          err.outputTokens,
        );
      }
      session.status = "error";
      session.updatedAt = new Date().toISOString();

      const errorMsg = err instanceof Error ? err.message : "Unknown error";
      this.logIngester?.append({
        sessionId,
        type: "error",
        content: errorMsg,
      });

      throw err;
    } finally {
      // Only this request's controller: a newer request may own the field.
      if (session.abortController === abortController) {
        session.abortController = null;
      }
    }
  }

  async streamPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
    onChunk?: (chunk: AIStreamChunk) => void,
  ): Promise<AIResponse> {
    const session = this.getSession(sessionId);
    session.status = "processing";
    session.updatedAt = new Date().toISOString();

    const abortController = new AbortController();
    session.abortController = abortController;

    const fullPrompt = this.buildFullPrompt(prompt, context, session.files);

    this.logIngester?.append({
      sessionId,
      type: "input",
      content: prompt,
    });

    try {
      const adapter = this.getAdapter();
      const chunkHandler = onChunk ?? ((_c: AIStreamChunk) => {});

      const result = await adapter.streamPrompt(
        fullPrompt,
        session.config,
        chunkHandler,
        abortController.signal,
      );

      await this.updateSessionStats(
        session,
        result.inputTokens,
        result.outputTokens,
      );

      this.logIngester?.append({
        sessionId,
        type: "output",
        content: result.content,
        tokenCount: result.outputTokens,
        model: result.model,
        durationMs: result.durationMs,
      });

      return {
        content: result.content,
        model: result.model,
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        durationMs: result.durationMs,
        metadata: result.metadata,
      };
    } catch (err) {
      // A reply without answer text was still billed: count its tokens.
      // (First, because counting marks the session active again.)
      if (err instanceof OpenRouterEmptyReplyError) {
        await this.updateSessionStats(
          session,
          err.inputTokens,
          err.outputTokens,
        );
      }
      session.status = "error";
      session.updatedAt = new Date().toISOString();

      const errorMsg = err instanceof Error ? err.message : "Unknown error";
      this.logIngester?.append({
        sessionId,
        type: "error",
        content: errorMsg,
      });

      throw err;
    } finally {
      // Only this request's controller: a newer request may own the field.
      if (session.abortController === abortController) {
        session.abortController = null;
      }
    }
  }

  // ── Extended Methods ─────────────────────────────────────────────────

  async listModels(): Promise<AIModelInfo[]> {
    try {
      const models = await fetchOpenRouterModels();
      // Return a shallow copy so callers can mutate freely.
      return models.map((m) => ({ ...m }));
    } catch (err) {
      this.log(
        "error",
        `listModels failed: ${err instanceof Error ? err.message : String(err)}`,
      );
      return [];
    }
  }

  async cancelRequest(sessionId: string): Promise<void> {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);

    if (session.abortController) {
      session.abortController.abort();
      session.abortController = null;
      session.status = "active";
      session.updatedAt = new Date().toISOString();
      this.log("info", `Request cancelled for session: ${sessionId}`);
    }
  }

  getCapabilities(): AIProviderCapabilities {
    return {
      streaming: true,
      // Prompts and attached files are sent as text, and the plugin does not
      // run tool calls, so it claims neither vision nor tool use.
      vision: false,
      fileAttachments: true,
      toolUse: false,
      mcpSupport: false,
      voiceMode: false,
      cancelSupport: true,
      modelListing: true,
    };
  }

  async attachFiles(
    sessionId: string,
    files: AIFileAttachment[],
  ): Promise<void> {
    const session = this.getSession(sessionId);
    session.files.push(...files);
    session.updatedAt = new Date().toISOString();
    this.log(
      "debug",
      `Attached ${files.length} file(s) to session ${sessionId}`,
    );
  }

  // ── Standard Methods ─────────────────────────────────────────────────

  async getSessionLogs(
    _sessionId: string,
    _filter?: AILogFilter,
  ): Promise<AILog[]> {
    return [];
  }

  async getUsageStats(sessionId: string): Promise<AIUsageStats> {
    const session = this.sessions.get(sessionId);
    return (
      session?.stats ?? {
        inputTokens: 0,
        outputTokens: 0,
        requestCount: 0,
        estimatedCostUsd: 0,
      }
    );
  }

  async configureSession(
    sessionId: string,
    config: Partial<AISessionConfig>,
  ): Promise<void> {
    const session = this.getSession(sessionId);
    Object.assign(session.config, config);
    session.updatedAt = new Date().toISOString();
  }

  async destroySession(sessionId: string): Promise<void> {
    const session = this.sessions.get(sessionId);
    if (session) {
      if (session.abortController) {
        session.abortController.abort();
        session.abortController = null;
      }
      session.status = "terminated";
      session.files = [];
      session.updatedAt = new Date().toISOString();
      this.log("info", `Session terminated: ${sessionId}`);
    }
  }

  async listSessions(): Promise<AISession[]> {
    return Array.from(this.sessions.values()).map((s) => this.toAISession(s));
  }

  async getSessionStatus(sessionId: string): Promise<AISessionStatus> {
    return this.sessions.get(sessionId)?.status ?? "terminated";
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    const adapter = this.getAdapter();
    return adapter.healthCheck();
  }

  // ── `vibe ai run` / `vibe ai sdk` integration ────────────────────────

  /**
   * OpenRouter is SDK-only — there is no canonical CLI binary, so this
   * always returns null. `vibe ai run openrouter` will surface a helpful
   * error directing the user to `vibe ai sdk openrouter` instead.
   */
  getCliLaunchSpec(): {
    binary: string;
    baseArgs?: string[];
    env?: Record<string, string>;
  } | null {
    return null;
  }

  async sdkOneShot(opts: {
    prompt: string;
    model?: string;
    maxTokens?: number;
    extras?: Record<string, unknown>;
  }): Promise<{ text: string; usage?: unknown }> {
    const adapter = new OpenRouterSdkAdapter(() => this.resolveAuth());
    const config: AISessionConfig = {
      name: "vibe-ai-sdk",
      agentType: PROVIDER_NAME,
      model: opts.model ?? DEFAULT_MODEL,
      maxTokens: opts.maxTokens,
      providerConfig: opts.extras,
    };
    const result = await adapter.sendPrompt(opts.prompt, config);
    return {
      text: result.content,
      usage: {
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        model: result.model,
        durationMs: result.durationMs,
      },
    };
  }

  // ── Private Helpers ──────────────────────────────────────────────────

  private getSession(sessionId: string): ManagedSession {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);
    if (session.status === "terminated")
      throw new Error("Session is terminated");
    return session;
  }

  private buildFullPrompt(
    prompt: string,
    context?: AIContext[],
    files?: AIFileAttachment[],
  ): string {
    let fullPrompt = prompt;

    if (context && context.length > 0) {
      const contextStr = context
        .map((c) => `--- Context (${c.type}): ---\n${c.content}`)
        .join("\n\n");
      fullPrompt = `${prompt}\n\n${contextStr}`;
    }

    if (files && files.length > 0) {
      const fileStr = files
        .map((f) => {
          const textContent =
            typeof f.content === "string"
              ? f.content
              : f.content.toString("utf-8");
          return `--- File: ${f.filename} (${f.mimeType}, ${f.size} bytes) ---\n${textContent}`;
        })
        .join("\n\n");
      fullPrompt = `${fullPrompt}\n\n${fileStr}`;
    }

    return fullPrompt;
  }

  private async updateSessionStats(
    session: ManagedSession,
    inputTokens: number,
    outputTokens: number,
  ): Promise<void> {
    const model = session.config.model || DEFAULT_MODEL;

    session.stats.inputTokens += inputTokens;
    session.stats.outputTokens += outputTokens;
    session.stats.requestCount += 1;

    // Pricing comes from the live OpenRouter model list (cached). Skip cost
    // accounting silently if the cache hasn't been populated yet — listModels
    // will warm it on first frontend call.
    let modelInfo: AIModelInfo | undefined;
    try {
      const models = await fetchOpenRouterModels();
      modelInfo = models.find((m) => m.id === model);
    } catch {
      modelInfo = undefined;
    }

    if (modelInfo) {
      const cost =
        (inputTokens / 1_000_000) * modelInfo.inputPricePerMToken +
        (outputTokens / 1_000_000) * modelInfo.outputPricePerMToken;
      session.stats.estimatedCostUsd += cost;
    }

    if (!session.stats.modelBreakdown) {
      session.stats.modelBreakdown = {};
    }
    const breakdown = session.stats.modelBreakdown[model] ?? {
      inputTokens: 0,
      outputTokens: 0,
      requestCount: 0,
    };
    breakdown.inputTokens += inputTokens;
    breakdown.outputTokens += outputTokens;
    breakdown.requestCount += 1;
    session.stats.modelBreakdown[model] = breakdown;

    session.status = "active";
    session.updatedAt = new Date().toISOString();
  }

  private toAISession(s: ManagedSession): AISession {
    return {
      id: s.id,
      name: s.config.name,
      status: s.status,
      agentType: s.config.agentType,
      provider: PROVIDER_NAME,
      config: s.config,
      stats: s.stats,
      createdAt: s.createdAt,
      updatedAt: s.updatedAt,
    };
  }

  private log(level: "info" | "error" | "debug", msg: string): void {
    this.logger?.[level](msg);
  }
}

// ── Plugin Export ────────────────────────────────────────────────────────

function createPrereqsRoutes() {
  // OpenRouter is SDK-only: no binary prerequisite, always satisfied.
  return new Elysia({ prefix: "/prereqs" })
    .get("/status", () => ({
      satisfied: true,
      missing: [],
    }))
    .post("/install", () => ({
      ok: true,
      installed: [],
      pendingSudo: [],
      errors: [],
    }));
}

const PLUGIN_NAME = "openrouter";

/** The version in package.json, so `vibe plugin list` shows the released version (BOFF-25807). */
function readPackageVersion(): string {
  try {
    const pkgPath = new URL("../package.json", import.meta.url);
    const parsed = JSON.parse(readFileSync(pkgPath, "utf-8")) as {
      version?: unknown;
    };
    if (typeof parsed.version === "string" && parsed.version.trim()) {
      return parsed.version.trim();
    }
  } catch {
    /* fallback below if package.json is unavailable */
  }
  return "0.0.0";
}

const PLUGIN_VERSION = readPackageVersion();

type OpenRouterVibePlugin = VibePlugin & {
  providers?: { ai?: AIAgentProvider };
};

/**
 * One provider per profile: each profile gets its own sessions, cached
 * credentials, adapter and lifecycle, and stopping one profile leaves the
 * others running (BOFF-25808, the same fix as BOFF-17650 for the other
 * providers).
 */
export const createPlugin = (_ctx: ProfileContext): OpenRouterVibePlugin => {
  const provider = new OpenRouterProvider();

  const lifecycle = createLifecycleHooks({
    name: PLUGIN_NAME,
    telemetryEventName: "ai.provider.ready",
    onInit: (hostServices: HostServices) => {
      provider.setHostServices(hostServices);
      new TelemetryEmitter(PLUGIN_NAME, PLUGIN_VERSION, hostServices).emit(
        "ai.provider.ready",
        { provider: PLUGIN_NAME },
      );
    },
    onShutdown: async () => {
      await provider.destroyAllSessions();
      provider.dispose();
    },
  });

  return {
    capabilities: {
      secrets: "read",
      // SDK-only provider: it calls the OpenRouter HTTP API through
      // @openrouter/sdk and never starts a process, so it does not ask the
      // agent for the subprocess ability (BOFF-25808).
      subprocess: false,
      gateway: false,
      telemetry: true,
    },
    name: PLUGIN_NAME,
    version: PLUGIN_VERSION,
    description: "OpenRouter AI agent provider for VibeControls (SDK)",
    tags: ["provider", "integration"],
    apiPrefix: API_PREFIX,
    prerequisites: [],
    providers: { ai: provider },
    createRoutes: () => createPrereqsRoutes(),
    onServerStart: lifecycle.onServerStart,
    onServerStop: lifecycle.onServerStop,
  };
};
