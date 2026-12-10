# go-ai

A small, provider-neutral Go library for text, structured JSON, conversations and tool calling with OpenAI Responses, Gemini generateContent, Claude Messages and OpenRouter Chat Completions. It requires Go 1.25 or later and has no external dependencies.

```sh
go get github.com/Dzarlax-AI/go-ai
```

Construct a provider with `openai.New`, `gemini.New`, `anthropic.New` or `openrouter.New` and an `ai.Config`, then call `Generate` with a context and request. See the [compilable examples](examples/example_test.go) for text, structured JSON and a tool loop; they use a synthetic HTTP transport and require no API key or network access.

## Configuration

`Config.APIKey` is required; the library does not load environment variables. `Config.HTTPClient` and `Config.BaseURL` are optional. BaseURL is the API collection, not a per-model template: OpenAI ends in `/v1`, Gemini in `/v1beta/models` (or another version's `/models`), Claude in `/v1`, OpenRouter in `/api/v1`. The default client has a 60-second timeout; callers may supply their own client and context deadlines.

Each call performs at most one HTTP attempt and does not follow redirects or retry. Callers own retry policy, application-level validation, and safe handling of generated text. Request and response bodies are bounded to 8 MiB and 2 MiB respectively. Errors do not include upstream bodies, messages or transport URLs. OpenRouter can report failures inside an HTTP 200 body; these become the same `http` errors with the reported status. HTTP 408, 429 and 5xx are marked retryable.

## Requests and responses

A request has a model and either `Prompt` (one user message) or `Messages` (a conversation), not both. `Instructions` carries system guidance through each provider's dedicated field. Optional fields are `Temperature`, `MaxOutputTokens`, `Schema`, `Tools`, `ToolChoice` and `Reasoning`. A request that uses only `Prompt` and the original options produces exactly the same request body as before v0.2.

A response is complete, a refusal, or incomplete; refusal text is not exposed. `FinishReason` is the provider's raw value. `IncompleteReason` is `max_output_tokens`, `content_filter` or `other`, and is set only for incomplete responses. A complete response has text, tool calls, or both. `Response.Message` is the assistant turn to append to the conversation; it is empty for refusals.

Message roles are `user`, `assistant` and `tool`. A tool message carries a `ToolResult` with the `CallID` of an earlier tool call and an `IsError` flag. Claude receives the flag natively; Gemini receives `{"error": ...}` instead of `{"output": ...}`; OpenAI and OpenRouter, which have no flag, receive the content as `{"error": "..."}` JSON text.

`Message.State` is opaque provider data that must be sent back unchanged: OpenAI reasoning items and message phases, Gemini thought signatures, Claude thinking blocks, OpenRouter `reasoning_details`. Gemini 3 rejects function-calling history without its signatures. Store State with the message (it is JSON-serializable) and return it as is. State is used only by the provider that produced it and only while the message's Text and ToolCalls still match it; an edited or foreign turn is rebuilt from Text and ToolCalls. A rebuilt turn has no signatures or reasoning items: OpenAI and Claude continue with less reasoning context, while Gemini 3 may reject a rebuilt function-call turn, so keep State for Gemini tool loops. OpenAI reasoning items without encrypted content cannot be replayed with `store: false` and are rebuilt the same way. Readable reasoning is never returned in response text. Unsigned reasoning text is dropped from State (Gemini thoughts, OpenRouter `reasoning.text` without a signature), but State can contain signed reasoning blocks in the exact form a provider requires them back (for example Claude models reached through OpenRouter), so treat it like the conversation itself and do not display or log it. Claude with `BudgetTokens` (older models) and forced tool choice is unsupported: manual extended thinking accepts only `auto` or `none`.

## Tools

`Tools` declares functions with a name (`[A-Za-z0-9_-]`, up to 64 characters, unique), optional description and a JSON Schema object for parameters. `ToolChoice` is `auto`, `none`, `required` or a named tool; the zero value keeps the provider default. Responses can contain several `ToolCalls`; arguments are JSON objects. Gemini may return calls without IDs: the library assigns IDs unique across responses (prefixed `local_`) and does not send them back to Gemini. The library never runs tools or loops: the caller executes calls, appends `Response.Message` and one tool message per call, and calls `Generate` again.

Tool parameters are passed through unchanged after basic checks (a JSON object with `type: "object"`, size and depth limits), because tool schemas, for example from MCP servers, often use keywords structured output rejects. `Tool.Strict` requests provider-enforced arguments and applies the structured-output normalization below. Gemini has no per-tool strict mode and returns `unsupported`.

## Images

Attach images to a user message with `Images`. `Data` is the raw file (the library encodes it for each provider); `MIME` is `image/jpeg`, `image/png`, `image/webp` or `image/gif`. A request takes at most 8 images, only on user messages (text may be empty), and the whole request must stay under 8 MiB after base64 encoding, so downscale large photos first.

```go
photo, _ := os.ReadFile("receipt.jpg")
resp, err := provider.Generate(ctx, ai.Request{
	Model: model,
	Messages: []ai.Message{{
		Role:   ai.RoleUser,
		Text:   "What is the total on this receipt?",
		Images: []ai.Image{{MIME: "image/jpeg", Data: photo}},
	}},
})
```

## Reasoning

`Reasoning` sets either an effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`) or `BudgetTokens`, not both.

| Reasoning | OpenAI | Gemini | Claude | OpenRouter |
|---|---|---|---|---|
| effort | `reasoning.effort` | `thinkingLevel`; `none` → `thinkingBudget: 0` | `output_config.effort`; `none` → thinking disabled; `minimal` unsupported | `reasoning.effort` |
| budget | unsupported | `thinkingBudget` | `thinking.budget_tokens` (≥1024, below the output limit) | `reasoning.max_tokens` |

Model capabilities are not checked locally: a model that rejects a level, disabled thinking, a budget, or a forced tool choice (current Claude models reject forced tool use) returns an HTTP error from the provider.

## Provider notes

Unsupported request features return an error with Kind `unsupported` before any HTTP request instead of being dropped silently. Malformed conversations return `invalid_request`.

- **Claude** uses API version `2026-10-21`, on which every model rejects `temperature`, so `Temperature` is unsupported. Claude requires an output limit; without `MaxOutputTokens` the library sends 8192. Usage input includes cache reads and writes; cached input is cache reads; total and reasoning counts are unknown. The request ID comes from the `request-id` header.
- Keep `Tools` on every request whose history contains tool calls: Claude and OpenRouter validate tool history against the declared tools.
- **OpenRouter** accepts model IDs such as `vendor/model` and `vendor/model:variant`. Its request ID is the response `id` when no header is present.
- **Gemini** field names `toolConfig.functionCallingConfig` and `thinkingBudget: 0` follow the published generateContent reference and have not been verified against a live request by this library's tests.

## Schemas

Schemas support object, array, string, number, integer and boolean, with properties, required, items, enum, description, nullable, boolean additionalProperties, and nested anyOf alternatives (including null). Combinations of anyOf with other validation keywords, $defs/$ref, and numeric or length limits are rejected. Types may be uppercase Gemini schema names. Unsupported constructs and schemas over 120,000 bytes are rejected before the HTTP request. OpenAI, Claude and OpenRouter require a root object, closed objects and every property required; originally optional properties become nullable. Callers must enforce their original constraints after generation. The library checks structured output for valid JSON, not conformance to the original schema, and skips the check when the response contains tool calls.

## Usage

Usage values are pointers: nil means the count is unknown. Cached input is included in input, and reasoning in output. OpenAI and OpenRouter counts remain unknown when omitted. Gemini uses ProtoJSON, which can omit zero-valued scalar fields: when prompt tokens are reported, an omitted cached count means zero; when candidate tokens are reported, omitted thoughts mean zero. Gemini output is candidate tokens plus thoughts, with thoughts also reported as the reasoning subset. If the corresponding prompt or candidate count is absent, its derived subset and output remain unknown. Total is the provider-reported total, never a sum that duplicates cached or reasoning tokens. See [Gemini usage metadata](https://ai.google.dev/api/generate-content#UsageMetadata) and [ProtoJSON default values](https://protobuf.dev/programming-guides/json/#presence-and-default-values).

## Testing consumers

Package `aitest` is a scripted fake `ai.Provider`: `aitest.New(aitest.Reply("hi"), aitest.Calls(...), aitest.Fail(err), aitest.Func(fn))` plays steps in order, records deep copies of requests (`Requests()`), reports unused steps (`Remaining()`), fills `Response.Message` like real providers, and returns `unexpected_call` when the script is exhausted.

Licensed under the [MIT License](LICENSE).
