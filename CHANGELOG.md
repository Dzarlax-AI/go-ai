# Changelog

## v0.11.0 — 2026-12-22

### Added

- `ai.ModelLister`: every client can list the models its key may use, with names, dates and token limits where the provider reports them. One call returns one page. The list of Grok models has not been checked against the live API.
- `aitest.NewLister`, the matching fake.

### Changed

- `RequestID` of successful DeepSeek calls is now the request ID from the response headers. It was the ID of the response object.

### Fixed

- OpenRouter aliases such as `~openai/gpt-sol-latest` are accepted as model IDs.
- `RequestID` is no longer empty for TypeSafe and for DeepSeek's HTTP errors. It comes from the providers' own response headers.

## v0.10.0 — 2026-12-22

This release contains everything planned as v0.5 to v0.10; those versions were not tagged. Read "Changed" before you upgrade from v0.4.0.

### Added

**Providers and models**

- Provider `xai` (Grok, Responses API at `https://api.grok.com/v1`): text, structured output, conversations, tools, images, reasoning and provider tools. It has not been checked against the live API.
- Provider `deepseek`: text, streaming, structured output, conversations, tools, reasoning, images, web search and link reading through DeepSeek's Responses API, with options for its content review and user separation.
- Provider `typesafe` (Jev), for decisions only.
- Package `models`: a dated catalog of documented model limits and capabilities.
- OpenAI fine-tuned model IDs (`ft:...`).

**Features**

- Streaming: every generation provider implements `ai.Streamer`. `Stream` reports text and tool calls while they arrive and returns the same `Response` as `Generate`. A stream that ends too early is a retryable error of kind `stream_interrupted`.
- `Request.ProviderTools`: web search, web fetch, code execution, X search and remote MCP servers run by the provider, where it supports them. `Response.Citations` holds the sources they found, with byte ranges in the text.
- `ai.Embedder` for OpenAI, Gemini and OpenRouter.
- `ai.Decider`: yes/no, choice and score questions answered with probabilities, for TypeSafe, OpenAI, Gemini and OpenRouter.
- `ai.File` and `Message.Files`: PDF, audio and video on user messages, where the provider supports them.
- `ToolResult.Images` and `ToolResult.Files`: images and PDF in tool results for OpenAI, Gemini 3 and later, and Claude; images for DeepSeek.
- `EffortMax` for OpenAI, Claude, OpenRouter and DeepSeek; Gemini and xAI return `unsupported`.
- Schemas accept local `$ref`/`$defs`, `const`, and the constraint keywords each provider enforces; `title`, `default` and `$schema` are dropped.
- `Error.Code`: a fixed classification of `http` errors (`context_length`, `invalid_history`, `quota`, `rate_limit` and others). It is also shown by `Error()`.
- `Usage.CacheWriteTokens` for OpenAI, Claude and OpenRouter, and `ReasoningTokens` for Claude.
- `aitest`: `Provider.Stream`, `Chunks`, `Interrupt`, and the fakes `Decider` and `Embedder`.

### Changed

- `ai.ToolResult` has slice fields, so values can no longer be compared with `==`.
- The default HTTP client times out after 10 minutes instead of 60 seconds. Set a context deadline if you relied on the old limit.
- Claude requests without `MaxOutputTokens` send 32000 instead of 8192.
- `EffortNone` returns `unsupported` on Gemini 4, `gemini-3.8-flash` and `gemini-2.5-pro`, which accept it but may still think.
- A request with neither `Prompt` nor `Messages` returns `invalid_request` before any HTTP request.
- A Claude `pause_turn` was `IncompleteOther` without State; it is now `IncompletePaused`, and `Response.Message` continues it.
- The cap on the serialized request rises from 8 MiB to 32 MiB. With provider tools, a response may have up to 16 MiB instead of 2 MiB.
- `aitest` returns a separate copy of the scripted response on every call, and its request copies include image data.

### Fixed

- Claude conversations no longer fail with HTTP 400 when instructions, tools or earlier messages change: reasoning that no longer matches its prefix is left out on replay. Claude `Message.State` gains a prefix fingerprint; it stays compatible with earlier versions in both directions.
- OpenAI responses with status `failed` keep their cause and retryability instead of becoming `invalid_response`.
- An error body that arrives with HTTP status 200 is an `http` error for Claude, Gemini and OpenAI too, instead of an incomplete or invalid response.
- Gemini reports reasoning and output tokens when the output limit ends a response before any answer.
- Gemini responses have a `RequestID`, taken from `responseId` when no header is present. OpenRouter HTTP errors carry the generation ID, and `response_too_large` errors the request ID.
- Claude and Qwen models through OpenRouter use prompt caching with `StableInstructions`.

If you used an untagged version with embeddings: `gemini-embedding-001` ignored `Purpose` and `Dimensions` there. Vectors made with `EmbedDocument` have to be created again.

## v0.4.0

### Added

- Image input: `Message.Images` (`ai.Image{MIME, Data}`) on user messages, sent before the message text. Supported by all four providers (Claude `image` blocks, OpenAI Responses `input_image`, Gemini `inlineData`, OpenRouter `image_url` data URLs). MIME must be `image/jpeg`, `image/png`, `image/webp` or `image/gif`; `Data` must not be empty; at most 8 images per request; images are allowed only on user messages, which may have no text if they carry images. Invalid input fails with `invalid_request` before any HTTP request. The 8 MiB cap on the serialized request is unchanged, and base64 adds about a third to image size. Requests without images are unchanged byte for byte.

## v0.3.0

### Added

- `Request.StableInstructions`: system guidance that stays the same across requests, sent before `Instructions` (joined by a blank line; `Request.SystemText` returns the joined text). Anthropic marks it, and the last message, with `cache_control: ephemeral`, so repeated calls (a tool loop, the next turn) read the prefix from Claude's prompt cache. OpenAI, Gemini and OpenRouter send the joined text as before and rely on their automatic prefix caching. Requests without it are unchanged.

## v0.2.0 — 2026-12-05

### Added

- Conversations: `Request.Messages` with `user`, `assistant` and `tool` roles, and `Request.Instructions` for system guidance. `Prompt` keeps working and produces the same request body as before.
- Function calling: `Request.Tools`, `Request.ToolChoice` (`auto`, `none`, `required`, a named tool), several `Response.ToolCalls` per response, and tool results with `CallID` and `IsError`. Optional strict tool schemas. The library does not run a tool loop.
- `Response.Message`, the assistant turn to append to history, with opaque `Message.State` that replays OpenAI reasoning items, Gemini thought signatures, Claude thinking blocks and OpenRouter reasoning details.
- `Response.IncompleteReason` (`max_output_tokens`, `content_filter`, `other`).
- `Request.Reasoning`: a provider-neutral effort level or a token budget, mapped to each provider. Readable reasoning is never returned in response text; opaque `Message.State` can contain signed reasoning blocks (Claude thinking) that must be sent back unchanged, so do not display or log State.
- Error kinds `unsupported` and `invalid_request`, returned before any HTTP request.
- Gemini tool results without provider call IDs are sent in call order, so results of parallel calls to the same tool are not swapped.
- Providers `anthropic` (Claude Messages API, version `2026-10-21`) and `openrouter` (Chat Completions, including errors reported in HTTP 200 bodies).
- Package `aitest` with a scripted fake provider for consumers' tests.

### Changed

- HTTP 408 responses are now marked retryable, like 429 and 5xx.
- Gemini refusals no longer populate `Response.Text`, matching OpenAI.

## v0.1.0

- Extracted the provider-neutral Go AI module from Evening News commit `7921d3e681f0897d60c41dc71eea74718b9f604f`, retaining its provider behavior and tests.
- Changed the module and import path to `github.com/Dzarlax-AI/go-ai`.
