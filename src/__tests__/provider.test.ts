/**
 * vibe-plugin-ai-openrouter Provider Tests
 *
 * Tests for the OpenRouterProvider class exported via the vibePlugin.
 */
import { beforeAll, beforeEach, describe, expect, it, mock } from "bun:test";
import { readFileSync } from "node:fs";

// Mock @openrouter/sdk before importing the plugin
mock.module("@openrouter/sdk", () => {
  class MockOpenRouter {
    chat = {
      send: mock(
        (req: { chatRequest: { stream?: boolean; model: string } }) => {
          if (req.chatRequest.model === "refused/key") {
            // What @openrouter/sdk throws for a wrong key (UnauthorizedResponseError).
            const err = Object.assign(new Error("User not found."), {
              statusCode: 401,
              name: "UnauthorizedResponseError",
            });
            return Promise.reject(err);
          }
          if (req.chatRequest.stream) {
            // Async iterable streaming chunks
            const chunks = [
              {
                choices: [{ delta: { content: "streamed " } }],
                model: req.chatRequest.model,
              },
              {
                choices: [{ delta: { content: "text" } }],
                model: req.chatRequest.model,
                usage: { promptTokens: 5, completionTokens: 15 },
              },
            ];
            return Promise.resolve({
              async *[Symbol.asyncIterator]() {
                for (const c of chunks) yield c;
              },
            });
          }
          return Promise.resolve({
            choices: [{ message: { content: "Hello from OpenRouter" } }],
            model: req.chatRequest.model,
            usage: { promptTokens: 10, completionTokens: 20 },
          });
        },
      ),
    };
  }
  return { OpenRouter: MockOpenRouter, default: MockOpenRouter };
});

// Stub the global fetch used for the live model list so listModels()
// doesn't hit the network during tests.
beforeAll(() => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = mock(async (url: string | URL | Request) => {
    const u = typeof url === "string" ? url : url.toString();
    if (u.includes("/api/v1/models")) {
      return new Response(
        JSON.stringify({
          data: [
            {
              id: "openai/gpt-4o-mini",
              name: "GPT-4o Mini",
              context_length: 128_000,
              top_provider: { max_completion_tokens: 16_384 },
              architecture: { input_modalities: ["text", "image"] },
              pricing: { prompt: "0.00000015", completion: "0.0000006" },
            },
            {
              id: "anthropic/claude-3.5-sonnet",
              name: "Claude 3.5 Sonnet",
              context_length: 200_000,
              top_provider: { max_completion_tokens: 8192 },
              architecture: { input_modalities: ["text", "image"] },
              pricing: { prompt: "0.000003", completion: "0.000015" },
            },
          ],
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }
    return originalFetch(url);
  }) as unknown as typeof fetch;
});

const { createPlugin, describeOpenRouterError } = await import("../index.js");
const vibePlugin = createPlugin({ name: "test", dataDir: "/tmp" });

const provider = vibePlugin.providers!.ai!;

describe("OpenRouterProvider", () => {
  const sessionConfig = {
    name: "test-session",
    agentType: "openrouter",
    model: "openai/gpt-4o-mini",
    maxTokens: 4096,
  };

  beforeEach(() => {
    process.env["OPENROUTER_API_KEY"] = "test-key-123";
  });

  // ── Session Lifecycle ───────────────────────────────────────────

  describe("createSession", () => {
    it("creates a new session with generated ID", async () => {
      const session = await provider.createSession({ ...sessionConfig });

      expect(session.id).toBeDefined();
      expect(session.name).toBe("test-session");
      expect(session.agentType).toBe("openrouter");
      expect(session.provider).toBe("openrouter");
      expect(session.status).toBe("active");
      expect(session.stats.inputTokens).toBe(0);
      expect(session.createdAt).toBeDefined();
    });

    it("uses provided sessionId from providerConfig", async () => {
      const session = await provider.createSession({
        ...sessionConfig,
        providerConfig: { sessionId: "custom-id-001" },
      });
      expect(session.id).toBe("custom-id-001");
    });

    it("returns existing session if ID already exists", async () => {
      const session1 = await provider.createSession({
        ...sessionConfig,
        providerConfig: { sessionId: "reuse-id" },
      });
      const session2 = await provider.createSession({
        ...sessionConfig,
        providerConfig: { sessionId: "reuse-id" },
      });
      expect(session1.id).toBe(session2.id);
      expect(session2.status).toBe("active");
    });
  });

  describe("configureSession", () => {
    it("updates session config", async () => {
      const session = await provider.createSession({ ...sessionConfig });
      await provider.configureSession(session.id, {
        model: "anthropic/claude-3.5-sonnet",
      });

      const sessions = await provider.listSessions();
      const updated = sessions.find((s) => s.id === session.id);
      expect(updated?.config.model).toBe("anthropic/claude-3.5-sonnet");
    });

    it("throws for non-existent session", async () => {
      await expect(
        provider.configureSession("does-not-exist", { model: "x" }),
      ).rejects.toThrow("not found");
    });
  });

  describe("destroySession", () => {
    it("terminates session and cleans up", async () => {
      const session = await provider.createSession({
        ...sessionConfig,
        providerConfig: { sessionId: "destroy-me" },
      });
      await provider.destroySession(session.id);
      const status = await provider.getSessionStatus(session.id);
      expect(status).toBe("terminated");
    });

    it("no-ops for unknown session ID", async () => {
      await provider.destroySession("nonexistent-session");
    });
  });

  describe("listSessions", () => {
    it("returns all sessions", async () => {
      const id = `list-test-${Date.now()}`;
      await provider.createSession({
        ...sessionConfig,
        providerConfig: { sessionId: id },
      });
      const sessions = await provider.listSessions();
      expect(sessions.length).toBeGreaterThanOrEqual(1);
      expect(sessions.some((s) => s.id === id)).toBe(true);
    });
  });

  describe("getSessionStatus", () => {
    it("returns status for existing session", async () => {
      const session = await provider.createSession({
        ...sessionConfig,
        providerConfig: { sessionId: `status-${Date.now()}` },
      });
      const status = await provider.getSessionStatus(session.id);
      expect(status).toBe("active");
    });

    it("returns terminated for unknown session", async () => {
      const status = await provider.getSessionStatus("totally-unknown");
      expect(status).toBe("terminated");
    });
  });

  // ── sendPrompt ──────────────────────────────────────────────────

  describe("refused key (BOFF-25808)", () => {
    it("names the cause and the next step instead of 'User not found.'", async () => {
      const session = await provider.createSession({
        ...sessionConfig,
        model: "refused/key",
        providerConfig: { sessionId: `refused-${Date.now()}` },
      });
      const err = await provider
        .sendPrompt(session.id, "hi")
        .catch((e: unknown) => e);
      expect(err).toBeInstanceOf(Error);
      const msg = (err as Error).message;
      expect(msg).toContain(
        "OpenRouter refused the API key (401: User not found.)",
      );
      expect(msg).toContain("OPENROUTER_API_KEY");
      expect(msg).not.toContain("test-key-123");
    });

    it("streams the same message as an error chunk", async () => {
      const session = await provider.createSession({
        ...sessionConfig,
        model: "refused/key",
        providerConfig: { sessionId: `refused-stream-${Date.now()}` },
      });
      const chunks: { type: string; content: string }[] = [];
      await expect(
        provider.streamPrompt!(session.id, "hi", undefined, (c) =>
          chunks.push(c),
        ),
      ).rejects.toThrow(/OpenRouter refused the API key/);
      expect(
        chunks.some((c) => c.type === "error" && /Next step/.test(c.content)),
      ).toBe(true);
    });

    it("explains 402 and 403, and leaves other errors alone", () => {
      const e402 = describeOpenRouterError(
        Object.assign(new Error("Insufficient credits"), { statusCode: 402 }),
      ) as Error;
      expect(e402.message).toContain("no credits left");
      const e403 = describeOpenRouterError(
        Object.assign(new Error("Key limit exceeded"), { statusCode: 403 }),
      ) as Error;
      expect(e403.message).toContain("403: Key limit exceeded");
      const other = new Error("socket hang up");
      expect(describeOpenRouterError(other)).toBe(other);
    });
  });

  describe("sendPrompt", () => {
    it("sends prompt via SDK adapter and returns response", async () => {
      const session = await provider.createSession({
        ...sessionConfig,
        providerConfig: { sessionId: `prompt-${Date.now()}` },
      });
      const response = await provider.sendPrompt(session.id, "What is 2+2?");

      expect(response.content).toBe("Hello from OpenRouter");
      expect(response.model).toBe("openai/gpt-4o-mini");
      expect(response.inputTokens).toBe(10);
      expect(response.outputTokens).toBe(20);
      expect(response.durationMs).toBeGreaterThanOrEqual(0);
    });

    it("accumulates usage stats across multiple prompts", async () => {
      const session = await provider.createSession({
        ...sessionConfig,
        providerConfig: { sessionId: `multi-prompt-${Date.now()}` },
      });
      await provider.sendPrompt(session.id, "First prompt");
      await provider.sendPrompt(session.id, "Second prompt");
      const stats = await provider.getUsageStats(session.id);
      expect(stats.inputTokens).toBe(20);
      expect(stats.outputTokens).toBe(40);
      expect(stats.requestCount).toBe(2);
    });

    it("throws for non-existent session", async () => {
      await expect(provider.sendPrompt("ghost", "Hello")).rejects.toThrow(
        "not found",
      );
    });

    it("throws for terminated session", async () => {
      const session = await provider.createSession({
        ...sessionConfig,
        providerConfig: { sessionId: `terminated-prompt-${Date.now()}` },
      });
      await provider.destroySession(session.id);
      await expect(provider.sendPrompt(session.id, "Hello")).rejects.toThrow(
        "terminated",
      );
    });
  });

  // ── getUsageStats ───────────────────────────────────────────────

  describe("getUsageStats", () => {
    it("returns zero stats for fresh session", async () => {
      const session = await provider.createSession({
        ...sessionConfig,
        providerConfig: { sessionId: `fresh-stats-${Date.now()}` },
      });
      const stats = await provider.getUsageStats(session.id);
      expect(stats.inputTokens).toBe(0);
      expect(stats.outputTokens).toBe(0);
      expect(stats.requestCount).toBe(0);
      expect(stats.estimatedCostUsd).toBe(0);
    });

    it("returns default stats for unknown session", async () => {
      const stats = await provider.getUsageStats("no-such-session");
      expect(stats.inputTokens).toBe(0);
      expect(stats.requestCount).toBe(0);
    });
  });

  // ── healthCheck ─────────────────────────────────────────────────

  describe("healthCheck", () => {
    it("returns ok when SDK is available", async () => {
      const result = await provider.healthCheck();
      expect(result.ok).toBe(true);
      expect(result.message).toContain("SDK");
    });
  });

  // ── getCapabilities ─────────────────────────────────────────────

  describe("getCapabilities", () => {
    it("returns SDK-mode capabilities", () => {
      const caps = provider.getCapabilities!();
      expect(caps.streaming).toBe(true);
      expect(caps.vision).toBe(false);
      expect(caps.fileAttachments).toBe(true);
      expect(caps.toolUse).toBe(false);
      expect(caps.cancelSupport).toBe(true);
      expect(caps.modelListing).toBe(true);
    });
  });

  // ── getMode / setMode ───────────────────────────────────────────

  describe("getMode / setMode", () => {
    it("always reports sdk mode", () => {
      expect(provider.getMode!()).toBe("sdk");
    });

    it("rejects non-sdk modes", () => {
      expect(() => provider.setMode!("cli")).toThrow();
    });

    it("accepts sdk mode setter as a no-op", () => {
      provider.setMode!("sdk");
      expect(provider.getMode!()).toBe("sdk");
    });
  });

  // ── listModels ──────────────────────────────────────────────────

  describe("listModels", () => {
    it("returns models from the live OpenRouter API", async () => {
      const models = await provider.listModels!();
      expect(models.length).toBeGreaterThanOrEqual(2);
      expect(models.every((m) => m.provider === "openrouter")).toBe(true);

      const sonnet = models.find((m) => m.id.includes("claude-3.5-sonnet"));
      expect(sonnet).toBeDefined();
      expect(sonnet!.contextWindow).toBe(200_000);
      expect(sonnet!.supportsVision).toBe(true);
      // Pricing converted from per-token to per-million.
      expect(sonnet!.inputPricePerMToken).toBeCloseTo(3, 5);
      expect(sonnet!.outputPricePerMToken).toBeCloseTo(15, 5);
    });

    it("returns a copy each call", async () => {
      const a = await provider.listModels!();
      const b = await provider.listModels!();
      expect(a).not.toBe(b);
      expect(a).toEqual(b);
    });
  });

  // ── cancelRequest ───────────────────────────────────────────────

  describe("cancelRequest", () => {
    it("throws for unknown session", async () => {
      await expect(provider.cancelRequest!("missing")).rejects.toThrow(
        "not found",
      );
    });
  });

  // ── attachFiles ─────────────────────────────────────────────────

  describe("attachFiles", () => {
    it("attaches files to an existing session", async () => {
      const session = await provider.createSession({
        ...sessionConfig,
        providerConfig: { sessionId: `files-${Date.now()}` },
      });
      await provider.attachFiles!(session.id, [
        {
          filename: "test.txt",
          mimeType: "text/plain",
          content: "hello",
          size: 5,
        },
      ]);
    });

    it("throws for non-existent session", async () => {
      await expect(
        provider.attachFiles!("none", [
          { filename: "f.txt", mimeType: "text/plain", content: "x", size: 1 },
        ]),
      ).rejects.toThrow("not found");
    });
  });
  describe("streamPrompt", () => {
    it("streams deltas then done and records usage", async () => {
      const session = await provider.createSession({
        ...sessionConfig,
        systemPrompt: "Be brief.",
        temperature: 0.2,
        providerConfig: { sessionId: `stream-${Date.now()}` },
      });
      const chunks: { type: string; content: string }[] = [];
      const result = await provider.streamPrompt!(
        session.id,
        "Hi",
        [{ id: "c1", type: "selection", content: "ctx" }],
        (c) => chunks.push(c),
      );
      expect(result.content).toBe("streamed text");
      expect(chunks.map((c) => c.type)).toEqual(["text", "text", "done"]);
      const stats = await provider.getUsageStats(session.id);
      expect(stats.inputTokens).toBe(5);
      expect(stats.outputTokens).toBe(15);
    });
  });

  describe("one-shot and launch spec", () => {
    it("answers a one-shot prompt through the SDK", async () => {
      const out = await provider.sdkOneShot({ prompt: "ping" });
      expect(out.text).toBe("Hello from OpenRouter");
    });

    it("has no CLI to launch", () => {
      expect(provider.getCliLaunchSpec()).toBeNull();
    });
  });

  describe("prerequisite routes", () => {
    it("reports no prerequisites", async () => {
      const routes = vibePlugin.createRoutes?.() as unknown as {
        handle(req: Request): Promise<Response>;
      };
      const status = await (
        await routes.handle(new Request("http://localhost/prereqs/status"))
      ).json();
      expect(status).toEqual({ satisfied: true, missing: [] });
      const install = await (
        await routes.handle(
          new Request("http://localhost/prereqs/install", { method: "POST" }),
        )
      ).json();
      expect(install).toMatchObject({ ok: true, installed: [] });
    });
  });

  describe("declared abilities", () => {
    it("asks only for the abilities an SDK-only provider uses", () => {
      expect(vibePlugin.capabilities).toEqual({
        secrets: "read",
        subprocess: false,
        gateway: false,
        telemetry: true,
      });
    });

    it("never starts a process, so subprocess stays false", () => {
      const source = readFileSync(
        new URL("../index.ts", import.meta.url),
        "utf8",
      );
      expect(source).not.toMatch(/node:child_process|Bun\.spawn|\bexeca\b/);
    });
  });

  describe("health without a key", () => {
    it("explains how to set the key", async () => {
      delete process.env["OPENROUTER_API_KEY"];
      const fresh = createPlugin({ name: "nokey", dataDir: "/tmp" }).providers!
        .ai!;
      const health = await fresh.healthCheck();
      expect(health.ok).toBe(false);
      expect(health.message).toContain("OPENROUTER_API_KEY");
    });
  });
});
