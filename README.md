# go-ai

A small, provider-neutral Go library for text, structured JSON, conversations, tool calling and embeddings with OpenAI Responses, Gemini generateContent, Claude Messages, xAI (Grok) Responses, DeepSeek Responses and OpenRouter Chat Completions. It requires Go 1.25 or later and has no external dependencies.

```sh
go get github.com/Dzarlax-AI/go-ai
```

Construct a provider with `openai.New`, `gemini.New`, `anthropic.New`, `xai.New`, `deepseek.New` or `openrouter.New` and an `ai.Config`, then call `Generate` with a context and request. See the [compilable examples](examples/example_test.go) for text, structured JSON and a tool loop; they use a synthetic HTTP transport and require no API key or network access.

## Configuration

`Config.APIKey` is required; the library does not load environment variables. `Config.HTTPClient` and `Config.BaseURL` are optional. BaseURL is the API collection, not a per-model template: OpenAI ends in `/v1`, Gemini in `/v1beta/models` (or another version's `/models`), Claude in `/v1`, xAI in `/v1`, DeepSeek is `https://api.deepseek.com` without a path, OpenRouter in `/api/v1`, TypeSafe in `/v1`. The default client has a 10-minute timeout, because reasoning models can take minutes to answer; set a context deadline or supply your own client for shorter limits.

Each call performs at most one HTTP attempt and does not follow redirects or retry. Callers own retry policy, application-level validation, and safe handling of generated text. Request bodies are bounded to 32 MiB and response bodies to 2 MiB (16 MiB with provider tools, 64 MiB for embeddings). Errors do not include upstream bodies, messages or transport URLs. OpenRouter and the Responses API can report failures inside an HTTP 200 body; these become the same `http` errors with the reported or equivalent status. HTTP 408, 429 and 5xx are marked retryable.

`Error.Code` classifies `http` errors with a fixed value: `context_length`, `invalid_history`, `invalid_schema`, `invalid_request`, `quota`, `rate_limit`, `auth`, `permission`, `not_found`, `content_policy`, `request_too_large`, `timeout`, `overloaded` or `server`. It is chosen from the status and known provider identifiers and phrases, never copied from upstream text. Some providers signal a cause only in the message wording, so a specific code is a hint and an unrecognized cause falls back to the status. `quota` errors with HTTP 429 are still marked retryable; check the code before retrying.

## Requests and responses

A request has a model and exactly one of `Prompt` (one user message) or `Messages` (a conversation). `Instructions` carries system guidance through each provider's dedicated field. Optional fields are `Temperature`, `MaxOutputTokens`, `Schema`, `Tools`, `ProviderTools`, `ToolChoice` and `Reasoning`.

A response is complete, a refusal, or incomplete; refusal text is not exposed. `FinishReason` is the provider's raw value. `IncompleteReason` is `max_output_tokens`, `content_filter`, `paused` (see [Provider tools](#provider-tools)) or `other`, and is set only for incomplete responses. A complete response has text, tool calls, or both. `Response.Message` is the assistant turn to append to the conversation; it is empty for refusals and for incomplete responses without text, unless the reason is `paused`.

Message roles are `user`, `assistant` and `tool`. A tool message carries a `ToolResult` with the `CallID` of an earlier tool call and an `IsError` flag. Claude receives the flag natively; Gemini receives `{"error": ...}` instead of `{"output": ...}`; OpenAI, xAI, DeepSeek and OpenRouter, which have no flag, receive the content as `{"error": "..."}` JSON text.

`Message.State` is opaque provider data that must be sent back unchanged: OpenAI and xAI reasoning items and message phases, DeepSeek reasoning items (readable text), Gemini thought signatures, Claude thinking blocks, OpenRouter `reasoning_details`. Gemini 3 rejects function-calling history without its signatures. Store State with the message (it is JSON-serializable) and return it as is. State is used only by the provider that produced it and only while the message's Text and ToolCalls still match it; an edited or foreign turn is rebuilt from Text and ToolCalls. A rebuilt turn has no signatures or reasoning items: OpenAI and Claude continue with less reasoning context, while Gemini 3 may reject a rebuilt function-call turn, so keep State for Gemini tool loops. OpenAI reasoning items without encrypted content cannot be replayed with `store: false` and are rebuilt the same way. Readable reasoning is never returned in response text. Unsigned reasoning text is dropped from State (Gemini thoughts, OpenRouter `reasoning.text` without a signature), but State can contain signed reasoning blocks in the exact form a provider requires them back (for example Claude models reached through OpenRouter), so treat it like the conversation itself and do not display or log it.

Claude binds each reasoning block to the instructions, tools and messages before it, and current models reject a request that changes them. State records a fingerprint of that prefix; when it no longer matches, the library leaves out the reasoning up to the change, so the request succeeds with less reasoning context. To keep the reasoning, send the same `StableInstructions`, `Instructions` and `Tools` for the whole conversation and put changing values such as the current time in the newest user message. State saved before v0.5 has no fingerprint and is replayed as is.

Claude with `BudgetTokens` (older models) and forced tool choice is unsupported: manual extended thinking accepts only `auto` or `none`.

## Streaming

Every provider also implements `ai.Streamer`. `Stream` takes a callback for progress and returns the same response and errors as `Generate`:

```go
resp, err := provider.Stream(ctx, req, func(e ai.Event) error {
	if e.Type == ai.EventText {
		fmt.Print(e.Text)
	}
	return nil
})
```

Events are the next piece of answer text or one complete tool call; reasoning is never reported. They are provisional: after some text the answer can still end in a refusal, an error or an incomplete response, so replace or withdraw what you have shown if `Stream` returns something else, and run tool calls only after it returns. An error from the callback stops the stream and is returned unchanged.

A stream that breaks off returns an error of kind `stream_interrupted`, which is retryable; the partial text is not returned as a response. The default client's 10-minute timeout covers the whole stream. One event is limited to 4 MiB, the raw stream to 64 MiB and the assembled response to 2 MiB; with provider tools, an event and the response may reach 16 MiB.

## Tools

`Tools` declares functions with a name (`[A-Za-z0-9_-]`, up to 64 characters, unique), optional description and a JSON Schema object for parameters. `ToolChoice` is `auto`, `none`, `required` or a named tool; the zero value keeps the provider default. Responses can contain several `ToolCalls`; arguments are JSON objects. Gemini may return calls without IDs: the library assigns IDs unique across responses (prefixed `local_`) and does not send them back to Gemini. The library never runs tools or loops: the caller executes calls, appends `Response.Message` and one tool message per call, and calls `Generate` again.

Tool parameters are passed through unchanged after basic checks (a JSON object with `type: "object"`, size and depth limits), because tool schemas, for example from MCP servers, often use keywords structured output rejects. `Tool.Strict` requests provider-enforced arguments and applies the structured-output normalization below. Gemini and DeepSeek have no such mode here and return `unsupported`. Grok enforces every tool schema; `Strict` only checks locally that the schema uses keywords it enforces.

## Provider tools

`ProviderTools` lets the model use tools that the provider runs itself. None are used unless you list them.

```go
resp, err := provider.Generate(ctx, ai.Request{
	Model:         model,
	Prompt:        "What changed in the latest Go release?",
	ProviderTools: []ai.ProviderTool{{Type: ai.ProviderWebSearch, AllowedDomains: []string{"go.dev"}}},
})
for _, c := range resp.Citations {
	fmt.Println(c.Title, c.URL)
}
```

| Tool | OpenAI | Gemini | Claude | xAI | OpenRouter | DeepSeek |
|---|---|---|---|---|---|---|
| `web_search` | yes | no domain filter | yes | up to 5 domains | yes | no domain filter |
| `web_fetch` | no | no domain filter | yes | no | no | `deepseek-flash`, no domain filter |
| `code_execution` | yes | yes | yes | yes | no | no |
| `x_search` | no | no | no | yes | no | no |
| `mcp` | yes | no | yes (beta) | yes | no | no |

- **Data and cost.** Searches, fetched addresses, code and MCP calls can carry parts of the conversation to third parties, and the provider runs them without asking. Most cost extra: see the prices of [OpenAI](https://developers.openai.com/api/docs/pricing), [Gemini](https://aistudio.google.com/docs/pricing), [Claude](https://platform.claude.com/docs/en/about-claude/pricing), [xAI](https://docs.grok.com/developers/models) and [OpenRouter](https://openrouter.ai/docs). Treat what the tools return as untrusted input to the model.
- **MCP.** The server needs an `https` URL, and `AllowedTools` is required: listing a tool approves every call to it. `AuthToken` goes to the provider.
- **Domains** are host names without a scheme, path or wildcard. OpenRouter chooses the search engine, and OpenAI's own search ignores blocked domains there, so `BlockedDomains` is `unsupported` for `openai/` models; for routers that choose the model, prefer `AllowedDomains`. An empty, non-nil `AllowedDomains` is `invalid_request`, because it would allow every site.
- **Citations** hold the source and, if known, the byte range of `Response.Text` that it supports; `Start` and `End` are both 0 otherwise. Grok puts numbered links into the text, and the range is that of the link; its longer list of sources that it opened without citing is not included. Claude reports no citations for `web_fetch`. Search providers require you to show the sources to your users.
- **Conversations.** `ToolCalls` contains only calls for you to run. What the provider's tools did is kept in `Message.State`, which can make it large, and is sent back unchanged. Keep `ProviderTools` the same during a conversation.
- **Pauses.** Claude can interrupt a long turn: the response is incomplete with the reason `paused`. Append `Response.Message` and send the same request again, a limited number of times; the text of all parts together is the answer. A paused turn that did not produce text can only be continued: with a user message after it, or as the last message for another provider, the request is `invalid_request`.
- **Claude and code.** A turn that continues after a pause or a tool result keeps its sandbox. A new user message starts with a new one, so files do not carry over.
- **Claude, mixed calls.** If Claude calls your tool while its own call is still open, send only your tool result. With a user message after the result, the turn is rebuilt from its text and your calls, and what Claude's own tools found in it is lost.
- With provider tools, Gemini accepts only the default or `auto` tool choice, and combines them with your own `Tools` only on Gemini 3 and later. `required` and a named tool refer to `Tools` everywhere. Whether `Schema` works with provider tools depends on the model; Claude rejects schemas together with citations.

These encodings follow the documentation and have not been verified against live requests.

## Embeddings

The OpenAI, Gemini and OpenRouter clients implement `ai.Embedder`. Claude, xAI and DeepSeek document no such API.

```go
resp, err := embedder.Embed(ctx, ai.EmbedRequest{Model: model, Inputs: texts, Purpose: ai.EmbedDocument})
```

`Vectors` has one vector for each input, in the same order. A request takes up to 2,048 texts; providers and models may allow fewer. `Dimensions` shortens the vectors if the model supports it. `Purpose` says whether the texts are search queries or the documents to be searched: OpenAI has no such setting and returns `unsupported`, `gemini-embedding-001` takes it as a task type, `gemini-embedding-2` as the documented text prefix, and OpenRouter as `input_type`, whose meaning depends on the upstream model. Vectors of `gemini-embedding-001` shorter than 3,072 are normalized by the library, as its documentation requires. Do not mix vectors of different models, sizes or prefixes in one index.

## Model catalog

Package `models` lists documented limits, input types, reasoning efforts and provider tools of current models: `models.Lookup("anthropic", "claude-opus-5-6")`. It is maintained by hand and `models.Updated` is the date of the last check; nil means that the documentation does not say. The clients never consult it, so an outdated entry cannot block a request.

## Decisions

Some models answer closed questions with probabilities instead of text. `ai.Decider` covers them; it is implemented by `typesafe.New` (Jev) and by the OpenAI, Gemini and OpenRouter clients. xAI, Claude and DeepSeek document no such API.

```go
resp, err := decider.Decide(ctx, ai.DecisionRequest{
	Model: model,
	Input: ticket,
	Questions: []ai.Question{
		{Name: "urgent", Type: ai.QuestionYesNo, Instructions: "Does this need an answer today?"},
		{Name: "team", Type: ai.QuestionChoice, Instructions: "Which team owns it?",
			Options: []ai.Option{{Value: "billing", Description: "Invoices and refunds"}, {Value: "support"}}},
	},
})
```

- The input is text (`Input`) or a JSON object or array (`Data`), with up to 8 images. `Files` work with Gemini only and are `unsupported` elsewhere. Questions are `yes_no`, `choice` (2–255 options) or `score` (2–10 levels from low to high).
- `Decisions` follow the order of the questions. A `Refused` decision is not a "no", and a missing or impossible answer is an `invalid_response` error. A request that Gemini blocks returns every question as refused.
- Tune thresholds for each model. Providers define `Confidence` differently, and `gemini-decision-1` never reports a yes/no probability outside 0.01–0.99, so a check such as `> 0.99` never fires. Pin a versioned Jev model instead of an alias, because probabilities shift between versions.
- TypeSafe puts images and long input behind "danger zone" headers. The library sends them only with `typesafe.NewWithOptions(cfg, typesafe.Options{AllowImages: true, LongContext: true})`; images are otherwise `unsupported`. Jev and OpenRouter take PNG and JPEG only.
- Limits: 400 questions for OpenAI and 1,000 for Gemini. Gemini's API is in beta.

These clients follow the providers' documentation and have not been verified against live requests.

## Images and files

Attach images to a user message with `Images`. `Data` is the raw file (the library encodes it for each provider); `MIME` is `image/jpeg`, `image/png`, `image/webp` or `image/gif` (Grok has no GIF support and returns `unsupported`). A message with attachments may have no text. A request takes at most 8 images and 8 files, and must stay under 32 MiB after base64 encoding, which adds a third. Providers and models may set lower limits.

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

`Files` attaches documents, recordings and videos the same way: `ai.File{Name, MIME, Data}`, with an optional name. A tool result can also carry `Images` and PDF `Files` for the model to look at.

| Input | OpenAI | Gemini | Claude | xAI | OpenRouter | DeepSeek |
|---|---|---|---|---|---|---|
| `application/pdf` | yes | yes | yes | no | yes | no |
| `audio/mpeg`, `audio/wav` | yes | yes | no | no | yes | no |
| `video/mp4`, `video/webm` | no | yes | no | no | yes | no |
| images and PDF in tool results | yes | Gemini 3 and later, no GIF | yes | no | no | images only |
| audio and video in tool results | no | no | no | no | no | no |

"No" means that the provider's documentation does not describe an inline form; the library returns `unsupported` before any request. OpenAI and Gemini do document some media in tool results, which the library does not support yet. The model must accept the input too: whether it does is not checked locally. OpenRouter converts PDFs for models that cannot read them, possibly with a paid OCR engine. These encodings follow the documentation and have not been verified against live requests.

## Reasoning

`Reasoning` sets either an effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) or `BudgetTokens`, not both.

| Reasoning | OpenAI | Gemini | Claude | xAI | OpenRouter | DeepSeek |
|---|---|---|---|---|---|---|
| effort | `reasoning.effort` | `thinkingLevel`; `none` → `thinkingBudget: 0`, unsupported on Gemini 4; `max` unsupported | `output_config.effort`; `none` → thinking disabled; `minimal` unsupported | `reasoning.effort`; `minimal` and `max` unsupported | `reasoning.effort` | `reasoning.effort`; only `none`, `low`, `high` and `max` |
| budget | unsupported | `thinkingBudget` | `thinking.budget_tokens` (≥1024, below the output limit) | unsupported | `reasoning.max_tokens` | unsupported |

Model capabilities are otherwise not checked locally (Gemini 4 is the exception, because it silently ignores `none`): a model that rejects a level, disabled thinking, a budget, or a forced tool choice (current Claude models reject forced tool use) returns an HTTP error from the provider.

## Provider notes

Unsupported request features return an error with Kind `unsupported` before any HTTP request instead of being dropped silently. Malformed conversations return `invalid_request`.

- **Claude** uses API version `2026-10-21`, on which every model rejects `temperature`, so `Temperature` is unsupported. Claude requires an output limit; without `MaxOutputTokens` the library sends 32000. Thinking counts toward the limit, so raise it (up to 128000 on current models) for `xhigh` and `max`. Usage input includes cache reads and writes; the total is unknown. The request ID comes from the `request-id` header.
- Keep `Tools` on every request whose history contains tool calls: Claude and OpenRouter validate tool history against the declared tools.
- **xAI** follows its documentation and has not been verified against a live request. The default endpoint is `https://api.grok.com/v1`. Its output limit excludes reasoning tokens. If it reports reasoning outside output tokens, the library adds it, so reasoning stays a subset of output; if the reported total does not show which it is, output is unknown.
- **DeepSeek** follows its documentation and has not been verified against a live request.
  - Thinking is on by default. It fixes the temperature, so `Temperature` needs `Reasoning{Effort: ai.EffortNone}` and is `unsupported` otherwise. `ToolChoice` `required` or a named tool needs the same; the provider rejects them while thinking.
  - What the API would ignore, replace or change silently is `unsupported`: other efforts, `Temperature` and `required` with web tools on `deepseek-flash`, and images or `web_fetch` on `deepseek-v4-pro`.
  - In a conversation with `Tools`, DeepSeek wants the reasoning of all earlier turns back and may reject history without it. Keep `State`; turns written by another provider or edited have none.
  - `web_fetch` reads links in the latest user message. With `web_search` and thinking on, it does nothing: the search opens pages that it found itself, not the links of the message.
  - DeepSeek accepts no `Schema` together with web tools, and perhaps none with the content review.
  - With web tools or the content review, `MaxOutputTokens` limits each step of the answer, not the whole. A search with thinking can take about 20 steps.
  - PDF is `unsupported`, because it has to be uploaded and stored first.
  - `deepseek.NewWithOptions(cfg, deepseek.Options{SafetyCheck: true, UserID: "..."})` turns on the content review, which `deepseek-v4-pro` does not document, and separates your users for caching and safety.
  - The schema keywords below are those documented for strict functions; DeepSeek does not document the set for structured output.
- **OpenRouter** accepts model IDs such as `vendor/model` and `vendor/model:variant`. With `StableInstructions`, the library marks the prompt cache for `anthropic/` and `qwen/` models, which cache only on request. Its request ID is the response `id` when no header is present.
- **Gemini** field names `toolConfig.functionCallingConfig` and `thinkingBudget: 0` follow the published generateContent reference and have not been verified against a live request by this library's tests.

## Schemas

Schemas support object, array, string, number, integer and boolean, with properties, required, items, enum, const, description, nullable, boolean additionalProperties, nested anyOf alternatives (including null), and local references (`#/$defs/name` or `#`). `title`, `default` and `$schema` are dropped. Constraint keywords are accepted only where the provider enforces them:

| Keyword | OpenAI, OpenRouter | Gemini | Claude | xAI | DeepSeek |
|---|---|---|---|---|---|
| `pattern` | yes | no | yes | yes | yes |
| `format` | yes | `date`, `time`, `date-time` | yes | yes | `email`, `hostname`, `ipv4`, `ipv6`, `uuid` |
| `minLength`, `maxLength` | yes | no | no | yes | no |
| `minimum`, `maximum` | yes | yes | no | yes | yes |
| `exclusiveMinimum`, `exclusiveMaximum` | yes | no | no | yes | yes |
| `multipleOf` | yes | no | no | no | yes |
| `minItems`, `maxItems` | yes | yes | `minItems` 0 or 1 | yes | no |
| recursive references | yes | yes | no | yes | yes |

OpenRouter's upstream model may support less and then returns an HTTP error. Combinations of anyOf with other validation keywords, external references and other keywords are rejected. Types may be uppercase Gemini schema names. Unsupported constructs and schemas over 120,000 bytes are rejected before the HTTP request. OpenAI, Claude, DeepSeek and OpenRouter require a root object, closed objects and every property required; originally optional properties become nullable. Callers must enforce their original constraints after generation. The library checks structured output for valid JSON, not conformance to the original schema, and skips the check when the response contains tool calls.

## Usage

Usage values are pointers: nil means the count is unknown. Cached input and cache writes (`CacheWriteTokens`) are included in input, and reasoning in output. Cache writes can cost more than plain input. OpenAI and OpenRouter counts remain unknown when omitted. Gemini uses ProtoJSON, which can omit zero-valued scalar fields: when prompt tokens are reported, an omitted cached count means zero; when candidate tokens are reported, omitted thoughts mean zero. Gemini output is candidate tokens plus thoughts, with thoughts also reported as the reasoning subset. If the corresponding prompt or candidate count is absent, its derived subset and output remain unknown, unless the total shows that thoughts are the whole output. Total is the provider-reported total, never a sum that duplicates cached or reasoning tokens. See [Gemini usage metadata](https://ai.google.dev/api/generate-content#UsageMetadata) and [ProtoJSON default values](https://protobuf.dev/programming-guides/json/#presence-and-default-values).

## Testing consumers

Package `aitest` is a scripted fake `ai.Provider`: `aitest.New(aitest.Reply("hi"), aitest.Calls(...), aitest.Fail(err), aitest.Func(fn))` plays steps in order. `Stream` reports a reply in one piece, `aitest.Chunks("a", "b")` in the given pieces, and `aitest.Interrupt(err, "a")` fails after some text. The fake records deep copies of requests (`Requests()`), reports unused steps (`Remaining()`), fills `Response.Message` like real providers, and returns `unexpected_call` when the script is exhausted. `aitest.NewDecider(aitest.Decide(...), aitest.DecideFail(err))` does the same for `ai.Decider`, and `aitest.NewEmbedder(aitest.Embeddings(...), aitest.EmbedFail(err))` for `ai.Embedder`.

See the [roadmap](docs/roadmap.md) for planned work.

Licensed under the [MIT License](LICENSE).
