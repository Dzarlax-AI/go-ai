# Guide

Every feature in detail. Start with the [README](../README.md); the quirks of each API are in the [provider notes](providers.md).

- [Configuration](#configuration)
- [Requests and responses](#requests-and-responses)
- [Errors and limits](#errors-and-limits)
- [Conversations](#conversations)
- [Streaming](#streaming)
- [Tools](#tools)
- [Provider tools](#provider-tools)
- [Images and files](#images-and-files)
- [Reasoning](#reasoning)
- [Schemas](#schemas)
- [Embeddings](#embeddings)
- [Decisions](#decisions)
- [Usage](#usage)
- [Model catalog](#model-catalog)
- [Testing](#testing)

## Configuration

| `ai.Config` | |
|---|---|
| `APIKey` | Required. The library does not read environment variables. |
| `HTTPClient` | Optional. The default client has a 10-minute timeout, because reasoning models can take minutes to answer. Set a context deadline or supply your own client for shorter limits. |
| `BaseURL` | Optional. The [API collection](providers.md) to use instead of the default. |

## Requests and responses

A request has a `Model` and exactly one of `Prompt` (one user message) or `Messages` (a conversation). `Instructions` carries system guidance through each provider's own field. Everything else is optional: `Temperature`, `MaxOutputTokens`, `Schema`, `Tools`, `ProviderTools`, `ToolChoice` and `Reasoning`.

A response is complete, incomplete or a refusal:

- **Complete:** it has text, tool calls, or both.
- **Incomplete:** `IncompleteReason` is `max_output_tokens`, `content_filter`, `paused` (see [Pauses](#pauses)) or `other`.
- **Refusal:** the refusal text is not exposed.

`FinishReason` is the provider's raw value.

`Response.Message` is the assistant turn to append to the conversation. It is empty for refusals and for incomplete responses without text, unless the reason is `paused`.

## Errors and limits

Each call makes at most one HTTP attempt and does not follow redirects or retry. Retry policy, validation of the result and safe handling of generated text are yours.

| `Error.Kind` | Meaning |
|---|---|
| `unsupported` | The provider cannot do this; nothing was sent. |
| `invalid_request` | The request or conversation is malformed; nothing was sent. |
| `invalid_schema` | The library cannot express the schema for this provider; nothing was sent. |
| `http` | The provider reported an error; see `Code` and `StatusCode`. |
| `stream_interrupted` | The stream broke off; retryable. |
| `timeout`, `cancelled`, `transport`, `read` | The request or the reading of the response did not finish. |
| `invalid_response`, `invalid_json`, `response_too_large` | The provider's answer could not be used. |
| `configuration`, `invalid_options` | `ai.Config` or an option is wrong; nothing was sent. |

For `http` errors, `Code` is one of:

- **Fix the request:** `context_length`, `invalid_history`, `invalid_schema`, `invalid_request`, `request_too_large`, `not_found`, `content_policy`
- **Fix the account:** `auth`, `permission`, `quota`
- **Try later:** `rate_limit`, `timeout`, `overloaded`, `server`

`Code` is chosen from the status and from known identifiers and phrases. Some providers signal a cause only in the wording of the message, so treat a specific code as a hint; an unknown cause falls back to the status.

HTTP 408, 429 and 5xx are marked `Retryable`. That includes `quota` errors with HTTP 429, so check the code before retrying.

Errors never include upstream bodies, messages or transport URLs. OpenRouter and the Responses API can report a failure inside an HTTP 200 body; it becomes the same `http` error with the reported or equivalent status.

| Size limit | |
|---|---|
| request | 32 MiB |
| response | 2 MiB; 16 MiB with provider tools; 64 MiB for embeddings |
| one stream event | 4 MiB; 16 MiB with provider tools |
| raw stream | 64 MiB |

## Conversations

Message roles are `user`, `assistant` and `tool`. A tool message carries a `ToolResult` with the `CallID` of an earlier tool call and an `IsError` flag. Claude receives the flag as is, and Gemini receives `{"error": ...}` instead of `{"output": ...}`. The others have no flag and receive the content as the JSON text `{"error": "..."}`.

### State

`Message.State` is opaque provider data that must go back unchanged:

| Provider | State contains |
|---|---|
| OpenAI, xAI | reasoning items and message phases |
| DeepSeek | reasoning items with readable text |
| Gemini | thought signatures |
| Claude | thinking blocks |
| OpenRouter | `reasoning_details` |

- **Store it with the message.** It is JSON-serializable.
- **Treat it like the conversation itself.** Do not display or log it: it can contain readable reasoning, which the library never puts into the response text. Unsigned reasoning of Gemini and OpenRouter is dropped, but signed blocks stay in the form the provider requires.
- **Do not edit the message.** State is used only by the provider that produced it, and only while `Text` and `ToolCalls` still match it.

An edited or foreign turn is rebuilt from `Text` and `ToolCalls`, without reasoning:

- OpenAI and Claude continue with less reasoning context. OpenAI reasoning items without encrypted content are rebuilt the same way, because they cannot be replayed with `store: false`.
- Gemini 3 may reject a rebuilt turn with function calls.
- DeepSeek rejects a rebuilt turn with tool calls while thinking.

### Claude: reasoning and a stable prompt

Claude binds each reasoning block to the instructions, tools and messages before it, and current models reject a request that changes them. State records a fingerprint of that prefix. When it no longer matches, the library leaves out the reasoning up to the change, so the request succeeds with less reasoning context.

To keep the reasoning, send the same `StableInstructions`, `Instructions` and `Tools` for the whole conversation, and put changing values such as the current time in the newest user message. State saved before v0.5 has no fingerprint and is replayed as is.

## Streaming

Every provider implements `ai.Streamer`. `Stream` returns the same response and errors as `Generate`.

- An event is the next piece of answer text or one complete tool call. Reasoning is never reported.
- **Events are provisional.** After some text the answer can still end in a refusal, an error or an incomplete response. Replace or withdraw what you have shown if that happens, and run tool calls only after `Stream` returns.
- An error from your callback stops the stream and is returned unchanged.
- A stream that breaks off returns a retryable `stream_interrupted` error. The partial text is not returned as a response.
- The default client's 10-minute timeout covers the whole stream.

## Tools

A tool has a name (`[A-Za-z0-9_-]`, up to 64 characters, unique), an optional description and a JSON Schema object for its parameters. `ToolChoice` is `auto`, `none`, `required` or a named tool; the zero value keeps the provider's default.

A response can contain several `ToolCalls`, whose arguments are JSON objects. The library never runs tools: execute the calls, append `Response.Message` and one tool message per call, and call `Generate` again.

**Parameter schemas** are passed through unchanged after basic checks (`type: "object"`, size and depth), because tool schemas, for example from MCP servers, often use keywords that structured output rejects.

**`Tool.Strict`** asks the provider to enforce the arguments and applies the [schema rules](#schemas) below. Gemini and DeepSeek have no such mode here and return `unsupported`.

## Provider tools

`ProviderTools` are tools that the provider runs itself. None are used unless you list them.

| Tool | OpenAI | Gemini | Claude | Grok | OpenRouter | DeepSeek |
|---|---|---|---|---|---|---|
| `web_search` | yes | no domain filter | yes | up to 5 domains | yes | no domain filter |
| `web_fetch` | no | no domain filter | yes | no | no | `deepseek-flash`, no domain filter |
| `code_execution` | yes | yes | yes | yes | no | no |
| `x_search` | no | no | no | yes | no | no |
| `mcp` | yes | no | yes (beta) | yes | no | no |

### Data and cost

Searches, fetched addresses, code and MCP calls can carry parts of the conversation to third parties, and the provider runs them without asking. Treat what the tools return as untrusted input to the model.

Most cost extra: see the prices of [OpenAI](https://developers.openai.com/api/docs/pricing), [Gemini](https://aistudio.google.com/docs/pricing), [Claude](https://platform.claude.com/docs/en/about-claude/pricing), [xAI](https://docs.grok.com/developers/models) and [OpenRouter](https://openrouter.ai/docs).

### Domains

`AllowedDomains` and `BlockedDomains` are host names without a scheme, path or wildcard. An empty, non-nil `AllowedDomains` is `invalid_request`, because it would allow every site.

OpenRouter chooses the search engine, and OpenAI's own search ignores blocked domains there, so `BlockedDomains` is `unsupported` for `openai/` models. For routers that choose the model, prefer `AllowedDomains`.

### Citations

A citation holds the source and, if known, the byte range of `Response.Text` that it supports; otherwise `Start` and `End` are both 0. Search providers require you to show the sources to your users.

- Grok puts numbered links into the text, and the range is that of the link. Its longer list of sources that it opened without citing is not included.
- Claude reports no citations for `web_fetch`.

### MCP

The server needs an `https` URL. `AllowedTools` is required: listing a tool approves every call to it. `AuthToken` goes to the provider.

### Conversations with provider tools

`ToolCalls` contains only calls for you to run. What the provider's tools did is kept in `Message.State`, which can make it large. Keep `ProviderTools` the same during a conversation.

### Pauses

Claude can interrupt a long turn: the response is incomplete with the reason `paused`. Append `Response.Message` and send the same request again, a limited number of times. The text of all parts together is the answer.

A paused turn without text can only be continued. With a user message after it, or as the last message for another provider, the request is `invalid_request`.

### Combining with other features

- **Gemini** accepts only the default or `auto` tool choice with provider tools, and combines them with your own `Tools` only on Gemini 3 and later.
- **`ToolChoice`** `required` and a named tool refer to `Tools` everywhere.
- **`Schema`** with provider tools depends on the model. Claude rejects schemas together with citations, and DeepSeek together with web tools.
- **Claude's sandbox** is kept when a turn continues after a pause or a tool result. A new user message starts a new one, so files do not carry over.
- **Mixed calls.** If Claude calls your tool while its own call is still open, send only your tool result. With a user message after the result, the turn is rebuilt from its text and your calls, and what Claude's own tools found in it is lost.

## Images and files

`Data` is the raw file; the library encodes it. A message with attachments may have no text. A request takes at most 8 images and 8 files and must stay under 32 MiB after base64 encoding, which adds a third. Providers and models may set lower limits.

- **`Images`** are `image/jpeg`, `image/png`, `image/webp` or `image/gif` (no GIF for Grok).
- **`Files`** are `ai.File{Name, MIME, Data}`, with an optional name.
- A tool result can also carry `Images` and PDF `Files` for the model to look at.

| Input | OpenAI | Gemini | Claude | Grok | OpenRouter | DeepSeek |
|---|---|---|---|---|---|---|
| `application/pdf` | yes | yes | yes | no | yes | no |
| `audio/mpeg`, `audio/wav` | yes | yes | no | no | yes | no |
| `video/mp4`, `video/webm` | no | yes | no | no | yes | no |
| images and PDF in tool results | yes | Gemini 3 and later, no GIF | yes | no | no | images only |
| audio and video in tool results | no | no | no | no | no | no |

"No" means `unsupported` before any request, because the provider documents no inline form. The exception is media in tool results: OpenAI and Gemini document some that the library does not support yet. Whether the model accepts an input is not checked locally.

## Reasoning

`Reasoning` sets either an `Effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) or `BudgetTokens`, not both.

| Provider | Effort | `unsupported` efforts | `BudgetTokens` |
|---|---|---|---|
| OpenAI | `reasoning.effort` | — | unsupported |
| Gemini | `thinkingLevel`; `none` is `thinkingBudget: 0` | `max`; `none` on [some models](providers.md#gemini) | `thinkingBudget` |
| Claude | `output_config.effort`; `none` disables thinking | `minimal` | `thinking.budget_tokens`, at least 1024 and below the output limit |
| Grok | `reasoning.effort` | `minimal`, `max` | unsupported |
| OpenRouter | `reasoning.effort` | — | `reasoning.max_tokens` |
| DeepSeek | `reasoning.effort` | all but `none`, `low`, `high`, `max` | unsupported |

Apart from the Gemini models above, the library does not check locally what a model can do. A model that rejects a level, disabled thinking, a budget or a forced tool choice returns an HTTP error.

## Schemas

These rules apply to `Request.Schema` and to tools with `Strict`.

**Supported everywhere:** object, array, string, number, integer and boolean, with properties, required, items, enum, const, description, nullable, boolean additionalProperties, nested anyOf alternatives (including null), and local references (`#/$defs/name` or `#`). Types may be uppercase Gemini names.

**Dropped:** `title`, `default` and `$schema`.

**Accepted only where the provider enforces them:**

| Keyword | OpenAI, OpenRouter | Gemini | Claude | Grok | DeepSeek |
|---|---|---|---|---|---|
| `pattern` | yes | no | yes | yes | yes |
| `format` | yes | `date`, `time`, `date-time` | yes | yes | `email`, `hostname`, `ipv4`, `ipv6`, `uuid` |
| `minLength`, `maxLength` | yes | no | no | yes | no |
| `minimum`, `maximum` | yes | yes | no | yes | yes |
| `exclusiveMinimum`, `exclusiveMaximum` | yes | no | no | yes | yes |
| `multipleOf` | yes | no | no | no | yes |
| `minItems`, `maxItems` | yes | yes | `minItems` 0 or 1 | yes | no |
| recursive references | yes | yes | no | yes | yes |

**Rejected before the request:** anyOf combined with other validation keywords, external references, other keywords, and schemas over 120,000 bytes. OpenRouter's upstream model may support less and then returns an HTTP error.

**Optional properties become nullable** for OpenAI, Claude, DeepSeek and OpenRouter, which require a root object, closed objects and every property required.

**Validate the result yourself.** The library checks that the output is valid JSON, not that it matches your original schema. It skips the check when the response contains tool calls.

## Embeddings

The OpenAI, Gemini and OpenRouter clients implement `ai.Embedder`. Claude, xAI and DeepSeek document no such API.

- **`Inputs`:** up to 2,048 texts; providers and models may allow fewer.
- **`Dimensions`** shortens the vectors if the model supports it. The library normalizes vectors of `gemini-embedding-001` shorter than 3,072, as its documentation requires.
- **`Purpose`** says whether the texts are search queries or documents to be searched:

| Provider | `Purpose` becomes |
|---|---|
| OpenAI | `unsupported`; there is no such setting |
| `gemini-embedding-001` | a task type |
| `gemini-embedding-2` | the documented text prefix |
| OpenRouter | `input_type`, whose meaning depends on the upstream model |

Do not mix vectors of different models, sizes or prefixes in one index.

## Decisions

`ai.Decider` is implemented by `typesafe.New` (Jev) and by the OpenAI, Gemini and OpenRouter clients. xAI, Claude and DeepSeek document no such API. Gemini's is in beta.

- **Input** is text (`Input`) or a JSON object or array (`Data`), with up to 8 images. `Files` work with Gemini only. Jev and OpenRouter take PNG and JPEG only; [Jev has more conditions](providers.md#typesafe-jev).
- **Questions** are `yes_no`, `choice` (2–255 options) or `score` (2–10 levels from low to high). OpenAI takes up to 400 questions and Gemini 1,000.
- **`Decisions`** follow the order of the questions. A missing or impossible answer is an `invalid_response` error.
- **`Refused` is not a "no".** A request that Gemini blocks returns every question as refused.
- **Tune thresholds for each model.** Providers define `Confidence` differently, and `gemini-decision-1` never reports a yes/no probability outside 0.01–0.99, so a check such as `> 0.99` never fires.

## Usage

Counts are pointers: nil means unknown.

- **Input** includes cached input and cache writes (`CacheWriteTokens`), which can cost more than plain input.
- **Output** includes reasoning.
- **Total** is the number that the provider reported, never a sum of the library.

OpenAI and OpenRouter counts stay unknown when omitted. Gemini omits counts that are zero, so the library reads them this way:

- With a prompt count, a missing cached count is zero. With a candidate count, missing thoughts are zero.
- Output is candidate tokens plus thoughts, which are also reported as reasoning.
- Without a prompt or candidate count, the values derived from it stay unknown, unless the total shows that thoughts are the whole output.

See [Gemini usage metadata](https://ai.google.dev/api/generate-content#UsageMetadata) and [ProtoJSON default values](https://protobuf.dev/programming-guides/json/#presence-and-default-values).

## Model catalog

Package `models` lists documented limits, input types, reasoning efforts and provider tools of current models: `models.Lookup("anthropic", "claude-opus-5-6")`. It is maintained by hand, and `models.Updated` is the date of the last check. Nil means that the documentation does not say.

The clients never consult the catalog, so an outdated entry cannot block a request.

## Listing models

Every client, including `typesafe`, implements `ai.ModelLister`, which asks the provider for its current models. One call is one request and returns one page:

```go
var all []ai.Model
for r := (ai.ModelsRequest{}); ; {
	page, err := lister.ListModels(ctx, r)
	if err != nil {
		return err
	}
	all = append(all, page.Models...)
	if page.NextPageToken == "" {
		break
	}
	r.PageToken = page.NextPageToken
}
```

- **Only `ID` is always set.** The other fields hold what the provider reports and are otherwise nil, zero or empty. [What each provider reports](providers.md#model-lists)
- **A listed model may not work with this library.** OpenAI, for example, also lists image and speech models and does not mark them. Only OpenRouter is asked for a selection: models with text, embedding or decision output.
- **A missing model may still work.** TypeSafe lists only aliases, not versions. The only certain test is a request; an unknown model is usually the error code `not_found`.
- The list says nothing about tools, reasoning efforts or input types. For those, see the [catalog](#model-catalog).

## Testing

Package `aitest` plays a script in order and returns `unexpected_call` when it runs out:

| Fake | Steps |
|---|---|
| `aitest.New` for `ai.Provider` | `Reply("hi")`, `Calls(...)`, `Fail(err)`, `Func(fn)` |
| the same, for streams | `Chunks("a", "b")` reports text in pieces; `Interrupt(err, "a")` fails after some text |
| `aitest.NewDecider` | `Decide(...)`, `DecideFail(err)` |
| `aitest.NewEmbedder` | `Embeddings(...)`, `EmbedFail(err)` |
| `aitest.NewLister` | `Models(...)`, `ListFail(err)` |

`Requests()` returns deep copies of the requests, and `Remaining()` the number of unused steps. `Response.Message` is filled like that of real providers. `Stream` reports a `Reply` in one piece.
