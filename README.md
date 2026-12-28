# @vibecontrols/vibe-plugin-ai-openrouter

<!-- VIBECONTROLS_OSS_BODY_START -->

> OpenRouter SDK provider — pay-as-you-go to 100+ models.

## Install

```bash
vibe plugin install @vibecontrols/vibe-plugin-ai-openrouter
```

Or install the npm package directly into an existing project that hosts the VibeControls agent:

```bash
bun add @vibecontrols/vibe-plugin-ai-openrouter
# or
npm install @vibecontrols/vibe-plugin-ai-openrouter
```

## How it works

AI **providers** implement the `AIProvider` contract from `@vibecontrols/vibe-plugin-ai` (meta). Once installed and registered, the agent can route prompts, hooks and MCP requests through this provider alongside any others you have configured. The meta plugin handles fan-out, provider selection and capability negotiation.

This package is a **provider** registered against the `@vibecontrols/vibe-plugin-ai` meta plugin. Install the meta plugin first; this provider plugs into it.

## Configure

Set `OPENROUTER_API_KEY` in the agent config (per profile) or the environment. The plugin uses the official `@openrouter/sdk` client; OpenRouter has no CLI, so there is nothing to install. The model list comes live from `https://openrouter.ai/api/v1/models` (cached for an hour) with per-model pricing, so usage costs are reported.

Each agent profile keeps its own key, sessions and settings. Prompts and attached files are sent as text, cancelling a prompt aborts the request, and the plugin does not run tool calls.

### Reply length

When a session sets no token limit, a reply may use up to 16,384 output tokens, within the model's own output limit and the room its context window has left after the prompt. For a model that is not in the model list the limit stays 4,096. A reply that stops at the limit ends with a note saying so (send "continue" to get the rest, or raise the session's token limit), and the turn's metadata carries `truncated: true`. A reply without any answer text, for example from a reasoning model that spent the whole limit on reasoning, is reported as an error with the next step instead of an empty reply.

Stopping or reloading the plugin aborts requests that are still running, so OpenRouter stops writing, and charging the key for, answers nobody receives.

## Upstream

- **OpenRouter** — <https://openrouter.ai/>

## More

- npm: <https://www.npmjs.com/package/@vibecontrols/vibe-plugin-ai-openrouter>
- Source: <https://github.com/BurdenOff/vibe-plugin-ai-openrouter>
- Plugin contract / SDK: <https://github.com/BurdenOff/vibecontrols-plugin-sdk>
- Plugin catalogue: <https://vibecontrols.com/plugins/ai-openrouter>

<!-- VIBECONTROLS_OSS_BODY_END -->

<!-- VIBECONTROLS_OSS_FOOTER_START -->

---

## About VibeControls

**VibeControls** is the agentic engineering mission control for AI-native teams. Vibe-plugins extend the VibeControls agent with new providers, tools, sessions, tunnels, storage backends, and security stages.

- Website: <https://vibecontrols.com>
- Documentation: <https://docs.vibecontrols.com>
- Plugin SDK: <https://github.com/BurdenOff/vibecontrols-plugin-sdk>
- All plugins: <https://github.com/BurdenOff?q=vibe-plugin-&type=all>

## Credits

This plugin builds on the following upstream open-source projects. All trademarks and copyrights remain with their respective owners.

- **OpenRouter** — <https://openrouter.ai/>

## License

Released under the [MIT License](./LICENSE).

Copyright (c) 2026 Burdenoff Consultancy Services Private Limited, Algoshred Technologies Private Limited, and all its sister companies.

Maintainer: **Vignesh T.V** — <https://github.com/tvvignesh>

**Note**: this plugin is open source under MIT. The `@vibecontrols/agent` runtime that loads and orchestrates plugins is **closed source** and proprietary to Burdenoff Consultancy Services Pvt. Ltd. If you want a fully self-hostable agent, please open an issue or contact the maintainer.

<!-- VIBECONTROLS_OSS_FOOTER_END -->
