# Roadmap

What go-ai covers, what comes next, and what it deliberately leaves out. Detailed plans are in [ai-plans](ai-plans/); released changes are in the [changelog](../CHANGELOG.md). Versions below are intentions, not commitments.

## Principles

- One provider-neutral contract; the caller owns tool loops, retries, history and application-level validation.
- One HTTP attempt per call, no redirects, safe errors without upstream text, no external dependencies.
- An unsupported feature returns an explicit error instead of being dropped silently.
- Conversation history stays with the caller: no provider-side state (`store: false`, no `previous_response_id`).
- Credentials come from the caller; the library never reads the environment.

## Requirements

Priorities were set on 2026-12-05.

| # | Requirement | Status |
|---|---|---|
| **P0** | | |
| 1 | Conversations with separate instructions | v0.2 |
| 2 | Tool calling | v0.2 |
| 3 | Reason for an incomplete response | v0.2 |
| 4 | Reasoning control | v0.2, `max` in v0.5 |
| 5 | Explicit `unsupported` errors | v0.2 |
| 6 | Scripted fake provider for consumers' tests | v0.2 |
| **P1** | | |
| 7 | Streaming | v0.6 |
| 8 | Claude Messages API | v0.2 |
| 9 | OpenAI-compatible Chat Completions with a configurable base URL | OpenRouter in v0.2; a generic adapter is unscheduled |
| 10 | Building a provider from configuration | unscheduled |
| 11 | Optional tool loop helper | unscheduled |
| 12 | Wrappers: retry, fallback model, observability | unscheduled |
| 13 | Error classification | v0.5 (`Error.Code`) |
| **P2** | | |
| 14 | Embeddings | v0.9 |
| 15 | Prompt caching and cache accounting | v0.3, cache writes in v0.5 |
| 16 | Image input | v0.4; files and media in v0.8 |
| 17 | Typed provider-specific options | unscheduled |
| 18 | Model capability catalog | v0.9 |

## Versions

v0.5 to v0.10 were released together as v0.10.0 on 2026-12-22, and v0.11.0 followed on the same day.

| Version | Scope |
|---|---|
| v0.5 | Corrections for current models and the xAI (Grok) provider: [plan](ai-plans/2026-12-22-go-ai-v0.5.md) |
| v0.6 | Streaming for every generation provider: [plan for v0.6–v0.9](ai-plans/2026-12-22-go-ai-v0.6-v0.9.md) |
| v0.7 | A separate `Decider` contract for models that return probabilities instead of text: TypeSafe Jev and the Decisions APIs of OpenAI, Gemini and OpenRouter |
| v0.8 | More input: PDF and other files, audio, video, images in tool results |
| v0.9 | Provider-side tools with citations, a model capability catalog, embeddings |
| v0.10 | The DeepSeek provider: [plan](ai-plans/2026-12-22-go-ai-deepseek.md) |
| v0.11 | Listing the models a key may use (`ModelLister`): [plan](ai-plans/2026-12-22-go-ai-v0.11-models.md) |

Provider-side tools (web search, code execution, remote MCP) were first excluded so that behavior would not depend on the provider. They are back for full model coverage and must stay opt-in.

## Unscheduled ideas

- Uploading files (Files APIs). DeepSeek accepts PDF only this way. It needs a second request and storage at the provider, so it must be a separate, explicit call.
- Speech recognition, OCR and standalone search as contracts of their own, once more than one provider or a consumer needs them.

## Not planned

- Generating images, video or speech, and realtime (WebSocket) APIs: they are different protocols.
- Running tools or agent loops inside a provider package.
- Provider-side conversation storage.
