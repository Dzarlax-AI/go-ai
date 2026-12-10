# Changelog

## Unreleased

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
