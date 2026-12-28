/**
 * BOFF-36504: replies are no longer cut silently at 4096 tokens. The default
 * limit follows the model (up to 16,384), a reply cut at the limit says so,
 * and a reply without answer text (a reasoning model that used the whole
 * limit) is an error with the next step, never an empty "completed" reply.
 *
 * BOFF-36286: stopping the plugin aborts a request that is still running.
 * The test runs a real HTTP server that holds the request open and checks
 * that the connection is aborted when the plugin is disposed.
 */
import { afterAll, beforeAll, describe, expect, it, mock } from "bun:test";

interface ChatRequest {
  model: string;
  stream?: boolean;
  maxTokens?: number;
}

const requests: ChatRequest[] = [];
let holdUrl = "";

mock.module("@openrouter/sdk", () => {
  class MockOpenRouter {
    chat = {
      send: (
        req: { chatRequest: ChatRequest },
        options?: { signal?: AbortSignal },
      ) => {
        const r = req.chatRequest;
        requests.push(r);
        if (r.model === "hold/model") {
          // A real HTTP request, aborted through the plugin's signal.
          return fetch(holdUrl, { signal: options?.signal }).then(() => ({
            choices: [],
            model: r.model,
          }));
        }
        // OpenRouter reserves credits for the whole output limit; a key
        // with few credits is refused with 402 above what it can afford.
        const afford =
          r.model === "poor/model"
            ? 3_000
            : r.model === "broke/model"
              ? 100
              : 0;
        if (afford && (r.maxTokens ?? 0) > afford) {
          return Promise.reject(
            Object.assign(
              new Error(
                `This request requires more credits, or fewer max_tokens. You requested up to ${r.maxTokens} tokens, but can only afford ${afford}. To increase, visit https://openrouter.ai/settings/credits and upgrade to a paid account`,
              ),
              { statusCode: 402 },
            ),
          );
        }
        if (r.model === "buffered/model" && r.stream) {
          // Five chunks that arrive in one network read: the SDK yields them
          // without waiting, also after the request was aborted.
          return Promise.resolve({
            async *[Symbol.asyncIterator]() {
              for (let i = 1; i <= 5; i++) {
                yield {
                  model: r.model,
                  choices: [
                    {
                      delta: { content: `part ${i} ` },
                      ...(i === 5 ? { finishReason: "stop" } : {}),
                    },
                  ],
                };
              }
            },
          });
        }
        const cut = r.model === "cut/model";
        const think = r.model === "think/model";
        if (r.stream) {
          const chunks = think
            ? [
                { choices: [{ delta: { reasoning: "thinking..." } }] },
                { choices: [{ delta: {}, finishReason: "length" }] },
              ]
            : [
                { choices: [{ delta: { content: "Once upon a ti" } }] },
                {
                  choices: [
                    {
                      delta: { content: "" },
                      finishReason: cut ? "length" : "stop",
                    },
                  ],
                  usage: { promptTokens: 3, completionTokens: 7 },
                },
              ];
          return Promise.resolve({
            async *[Symbol.asyncIterator]() {
              for (const c of chunks) yield { ...c, model: r.model };
            },
          });
        }
        return Promise.resolve({
          choices: [
            think
              ? {
                  message: { content: "", reasoning: "thinking..." },
                  finishReason: "length",
                }
              : r.model === "empty/model"
                ? { message: { content: "" }, finishReason: "stop" }
                : {
                    message: { content: "Once upon a ti" },
                    finishReason: cut ? "length" : "stop",
                  },
          ],
          model: r.model,
          usage: { promptTokens: 3, completionTokens: 7 },
        });
      },
    };
  }
  return { OpenRouter: MockOpenRouter, default: MockOpenRouter };
});

const MODELS = [
  {
    id: "cut/model",
    context_length: 128_000,
    top_provider: { max_completion_tokens: 32_000 },
  },
  {
    id: "small/model",
    context_length: 128_000,
    top_provider: { max_completion_tokens: 8_192 },
  },
  {
    id: "tiny-context/model",
    context_length: 6_000,
    top_provider: { max_completion_tokens: 0 },
  },
  {
    id: "poor/model",
    context_length: 128_000,
    top_provider: { max_completion_tokens: 32_000 },
  },
  {
    id: "broke/model",
    context_length: 128_000,
    top_provider: { max_completion_tokens: 32_000 },
  },
  {
    id: "think/model",
    context_length: 128_000,
    top_provider: { max_completion_tokens: 16_384 },
  },
];

let server: ReturnType<typeof Bun.serve>;
let serverSawAbort: Promise<void>;
let serverGotRequest: Promise<void>;
const savedFetch = globalThis.fetch;
const savedKey = process.env["OPENROUTER_API_KEY"];

beforeAll(() => {
  let gotRequest = () => {};
  let sawAbort = () => {};
  serverGotRequest = new Promise((r) => (gotRequest = r));
  serverSawAbort = new Promise((r) => (sawAbort = r));
  server = Bun.serve({
    port: 0,
    fetch(req) {
      gotRequest();
      req.signal.addEventListener("abort", () => sawAbort());
      // Never answers: like a long reply that is still being written.
      return new Promise<Response>(() => {});
    },
  });
  holdUrl = `http://127.0.0.1:${server.port}/chat`;
  globalThis.fetch = (async (
    input: string | URL | Request,
    init?: RequestInit,
  ) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url.includes("/api/v1/models")) {
      return new Response(JSON.stringify({ data: MODELS }), {
        headers: { "content-type": "application/json" },
      });
    }
    return savedFetch(input, init);
  }) as typeof fetch;
  process.env["OPENROUTER_API_KEY"] = "test-key-36504";
});

afterAll(() => {
  // Other test files read their own model list.
  clearModelsCache();
  globalThis.fetch = savedFetch;
  server.stop(true);
  if (savedKey === undefined) delete process.env["OPENROUTER_API_KEY"];
  else process.env["OPENROUTER_API_KEY"] = savedKey;
});

const { createPlugin, clearModelsCache, defaultMaxTokens, lengthLimitNote } =
  await import("../index.js");

interface Provider {
  createSession(c: Record<string, unknown>): Promise<{ id: string }>;
  sendPrompt(
    id: string,
    p: string,
  ): Promise<{ content: string; metadata?: Record<string, unknown> }>;
  streamPrompt(
    id: string,
    p: string,
    context?: unknown[],
    onChunk?: (c: { type: string; content: string }) => void,
  ): Promise<{ content: string; metadata?: Record<string, unknown> }>;
  dispose(): void;
}

function provider(): Provider {
  clearModelsCache();
  return createPlugin({ name: "t", dataDir: "/tmp" }).providers!
    .ai! as unknown as Provider;
}

async function session(p: Provider, model: string): Promise<string> {
  return (await p.createSession({ name: "t", agentType: "openrouter", model }))
    .id;
}

describe("default output limit follows the model (BOFF-36504)", () => {
  it("asks for 16,384 tokens when the model allows more", async () => {
    const p = provider();
    await p.sendPrompt(await session(p, "cut/model"), "hi");
    expect(requests.at(-1)?.maxTokens).toBe(16_384);
  });

  it("stays within the model's own output limit", async () => {
    expect(await defaultMaxTokens("small/model", 10)).toBe(8_192);
  });

  it("leaves room for the prompt in a small context window", async () => {
    clearModelsCache();
    // 6000 - 3000/3 - 256 = 4744
    expect(await defaultMaxTokens("tiny-context/model", 3_000)).toBe(4_744);
  });

  it("counts the session's system prompt in the room it leaves", async () => {
    const p = provider();
    const id = (
      await p.createSession({
        name: "t",
        agentType: "openrouter",
        model: "tiny-context/model",
        systemPrompt: "s".repeat(3_000),
      })
    ).id;
    await p.sendPrompt(id, "p".repeat(3_000));
    // 6000 - 6000/3 - 256 = 3744
    expect(requests.at(-1)?.maxTokens).toBe(3_744);
  });

  it("keeps 4096 for a model it does not know", async () => {
    clearModelsCache();
    expect(await defaultMaxTokens("unknown/model", 10)).toBe(4_096);
  });

  it("keeps a limit the session set", async () => {
    const p = provider();
    const id = (
      await p.createSession({
        name: "t",
        agentType: "openrouter",
        model: "cut/model",
        maxTokens: 500,
      })
    ).id;
    await p.sendPrompt(id, "hi");
    expect(requests.at(-1)?.maxTokens).toBe(500);
  });
});

describe("a reply cut at the length limit says so (BOFF-36504)", () => {
  it("one-shot: note and metadata", async () => {
    const p = provider();
    const reply = await p.sendPrompt(await session(p, "cut/model"), "story");
    expect(reply.content).toBe(`Once upon a ti${lengthLimitNote(16_384)}`);
    expect(reply.metadata).toMatchObject({
      finishReason: "length",
      truncated: true,
      maxTokens: 16_384,
    });
  });

  it("streamed: the note arrives as the last text chunk", async () => {
    const p = provider();
    const chunks: Array<{ type: string; content: string }> = [];
    const reply = await p.streamPrompt(
      await session(p, "cut/model"),
      "story",
      undefined,
      (c) => chunks.push(c),
    );
    expect(chunks.at(-2)).toEqual({
      type: "text",
      content: lengthLimitNote(16_384),
    });
    expect(chunks.at(-1)?.type).toBe("done");
    expect(reply.content.endsWith(lengthLimitNote(16_384))).toBe(true);
    expect(reply.metadata?.truncated).toBe(true);
  });

  it("a normal reply gets no note", async () => {
    const p = provider();
    const reply = await p.sendPrompt(await session(p, "small/model"), "hi");
    expect(reply.content).toBe("Once upon a ti");
    expect(reply.metadata?.truncated).toBeUndefined();
    expect(reply.metadata?.finishReason).toBe("stop");
  });
});

describe("a reply without answer text is an error (BOFF-36504)", () => {
  it("one-shot: a reasoning model that used the whole limit", async () => {
    const p = provider();
    await expect(
      p.sendPrompt(await session(p, "think/model"), "story"),
    ).rejects.toThrow(
      "spent the whole limit of 16384 output tokens on reasoning and wrote no answer",
    );
  });

  it("streamed: an error chunk, no done", async () => {
    const p = provider();
    const chunks: Array<{ type: string; content: string }> = [];
    await expect(
      p.streamPrompt(await session(p, "think/model"), "story", undefined, (c) =>
        chunks.push(c),
      ),
    ).rejects.toThrow("raise the session's token limit");
    expect(chunks.at(-1)?.type).toBe("error");
    expect(chunks.some((c) => c.type === "done")).toBe(false);
  });

  it("still counts the billed tokens of an empty reply", async () => {
    const p = provider();
    const id = await session(p, "think/model");
    await expect(p.sendPrompt(id, "story")).rejects.toThrow("wrote no answer");
    const listed = (
      p as unknown as {
        listSessions(): Promise<
          Array<{
            id: string;
            status: string;
            stats: { inputTokens: number; outputTokens: number };
          }>
        >;
      }
    ).listSessions();
    const listedSession = (await listed).find((x) => x.id === id);
    expect(listedSession?.stats).toMatchObject({
      inputTokens: 3,
      outputTokens: 7,
    });
    // Counting the tokens does not hide the failure.
    expect(listedSession?.status).toBe("error");
  });

  it("an empty reply without reasoning", async () => {
    const p = provider();
    await expect(
      p.sendPrompt(await session(p, "empty/model"), "hi"),
    ).rejects.toThrow("returned an empty reply");
  });
});

describe("a higher default limit does not refuse a key with few credits (BOFF-36504)", () => {
  it("one-shot: retries once with the tokens the credits cover", async () => {
    const p = provider();
    const before = requests.length;
    const reply = await p.sendPrompt(await session(p, "poor/model"), "hi");
    expect(reply.content).toBe("Once upon a ti");
    expect(requests.slice(before).map((r) => r.maxTokens)).toEqual([
      16_384, 3_000,
    ]);
  });

  it("streamed: retries once before any text, then streams", async () => {
    const p = provider();
    const before = requests.length;
    const chunks: Array<{ type: string; content: string }> = [];
    const reply = await p.streamPrompt(
      await session(p, "poor/model"),
      "hi",
      undefined,
      (c) => chunks.push(c),
    );
    expect(reply.content).toBe("Once upon a ti");
    expect(chunks.some((c) => c.type === "error")).toBe(false);
    expect(requests.slice(before).map((r) => r.maxTokens)).toEqual([
      16_384, 3_000,
    ]);
  });

  it("keeps a limit the session set and explains the refusal", async () => {
    const p = provider();
    const id = (
      await p.createSession({
        name: "t",
        agentType: "openrouter",
        model: "poor/model",
        maxTokens: 5_000,
      })
    ).id;
    const before = requests.length;
    await expect(p.sendPrompt(id, "hi")).rejects.toThrow(
      "do not cover a reply of this length",
    );
    expect(requests.length - before).toBe(1);
  });

  it("does not retry when the credits cover almost nothing", async () => {
    const p = provider();
    const before = requests.length;
    await expect(
      p.sendPrompt(await session(p, "broke/model"), "hi"),
    ).rejects.toThrow("add credits at https://openrouter.ai/settings/credits");
    expect(requests.length - before).toBe(1);
  });
});

describe("stopping the plugin aborts a running request (BOFF-36286)", () => {
  it("no text arrives after the plugin stopped, also from chunks already read", async () => {
    const p = provider();
    const id = await session(p, "buffered/model");
    const texts: string[] = [];
    const outcome = await p
      .streamPrompt(id, "story", undefined, (c) => {
        if (c.type !== "text") return;
        texts.push(c.content);
        if (texts.length === 1) p.dispose();
      })
      .then(
        () => "answered",
        (e: unknown) => (e instanceof Error ? e.name : String(e)),
      );
    expect(texts).toEqual(["part 1 "]);
    expect(outcome).toBe("AbortError");
  });

  it("dispose() aborts the HTTP request that is still running", async () => {
    const p = provider();
    const id = await session(p, "hold/model");
    const reply = p.sendPrompt(id, "a long story");
    const settled = reply.then(
      () => "answered",
      (e: unknown) => (e instanceof Error ? e.name : String(e)),
    );
    await serverGotRequest;
    p.dispose();
    await serverSawAbort;
    expect(await settled).toBe("AbortError");
  });
});
