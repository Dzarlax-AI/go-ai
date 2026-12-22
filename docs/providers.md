# Provider notes

Defaults and quirks of each API. For the features themselves, see the [guide](guide.md).

| Provider | Constructor | API | Default `BaseURL` |
|---|---|---|---|
| OpenAI | `openai.New` | Responses | `https://api.openai.com/v1` |
| Gemini | `gemini.New` | generateContent | `https://generativelanguage.googleapis.com/v1beta/models` |
| Claude | `anthropic.New` | Messages | `https://api.anthropic.com/v1` |
| Grok | `xai.New` | Responses | `https://api.grok.com/v1` |
| DeepSeek | `deepseek.New` | Responses | `https://api.deepseek.com` |
| OpenRouter | `openrouter.New` | Chat Completions | `https://openrouter.ai/api/v1` |
| TypeSafe (Jev) | `typesafe.New` | decisions | `https://api.typesafe.ai/v1` |

`BaseURL` is the API collection, not a template for one model.

## Model lists

What [`ListModels`](guide.md#listing-models) fills in besides the ID:

| Provider | Name | Aliases | Created | Retires | Context limit | Output limit | Pages |
|---|---|---|---|---|---|---|---|
| OpenAI | | | yes | yes | | | only if the API splits the list |
| Gemini | yes | | | | input limit | yes | up to 1,000 models each |
| Claude | yes | | yes | yes | input limit | yes | up to 1,000 models each |
| Grok | | yes | yes | | yes | | no |
| DeepSeek | yes | | | | yes | yes | no |
| OpenRouter | yes | | yes | yes | yes | yes | only if the API splits the list |
| TypeSafe | | | yes | | | | no |

- **Grok:** its row follows the documentation; the list has not been checked against the live API.
- **OpenRouter:** the list follows the privacy settings and guardrails of the account and contains models with text, embedding or decision output. The library uses `/models/user`, because `/models` does not check the key.
- **Gemini** may report other limits than its documentation. On 2026-12-22 the list gave `gemini-4-carbon` 32,768 output tokens and the documentation 65,536; the [catalog](guide.md#model-catalog) follows the documentation.
- **TypeSafe** lists aliases such as `jev-latest`, not versions.

## Claude

- **Temperature** is `unsupported`: every model rejects it in API version `2026-10-21`, which the library uses.
- **Output limit.** Claude requires one. Without `MaxOutputTokens` the library sends 32000. Thinking counts toward the limit, so raise it (up to 128000 on current models) for `xhigh` and `max`.
- **Forced tools.** Current models reject forced tool use with an HTTP error. With `BudgetTokens` (older models) a forced tool choice is `unsupported`, because manual extended thinking accepts only `auto` or `none`.
- **Tools and history.** Keep `Tools` on every request whose history contains tool calls. Claude checks the history against them.
- **Changing the prompt** in the middle of a conversation costs reasoning context. See [Conversations](guide.md#claude-reasoning-and-a-stable-prompt).
- **Usage.** Input includes cache reads and writes; the total is unknown.
- **Request ID** comes from the `request-id` header.

## DeepSeek

**Thinking**

- It is on by default. `Temperature`, `ToolChoice` `required` and a named tool need `Reasoning{Effort: ai.EffortNone}`. While thinking, `Temperature` is `unsupported`, and the provider rejects the other two.
- While thinking, DeepSeek rejects history in which a turn with tool calls lacks its reasoning (`invalid_history`). Keep `State`. Turns that were edited or written by another provider have none; use `EffortNone` for such history.

**Web tools**

- `web_fetch` reads links in the latest user message. The model decides whether to read a link and may answer from memory instead.
- With `web_search` and thinking on, `web_fetch` does nothing: the search opens pages that it found itself, not the links of the message.
- `Schema` cannot be combined with web tools.
- `deepseek-v4-pro` searched without reporting `Citations`; its sources appeared only as links in the text.
- With web tools or the content review, `MaxOutputTokens` limits each step of the answer, not the whole. A search with thinking can take about 20 steps.

**Options.** `deepseek.NewWithOptions(cfg, deepseek.Options{SafetyCheck: true, UserID: "..."})` turns on the content review, which `deepseek-v4-pro` does not document, and separates your users for caching and safety.

**Unsupported**

- What the API would ignore, replace or change silently: other efforts, `Temperature` and `required` with web tools on `deepseek-flash`, and images or `web_fetch` on `deepseek-v4-pro`.
- PDF, because it has to be uploaded and stored first.

The [schema keywords](guide.md#schemas) are those documented for strict functions; DeepSeek does not document the set for structured output.

## Gemini

- **Turning thinking off.** `none` is `unsupported` on Gemini 4, `gemini-3.8-flash` and `gemini-2.5-pro`, which accept it but may still think. `gemini-3.5-flash-lite` and `gemini-3.1-pro-preview` reject it with HTTP 400; on the former, `minimal` produced no thoughts in a live check.
- **Tool loops.** Gemini 3 rejects function-calling history without its signatures, so keep `State`.
- **Tool call IDs.** Gemini may return calls without IDs. The library assigns IDs that are unique across responses (prefixed `local_`) and does not send them back.
- **Request ID.** Gemini sends no such header, so the request ID of a generation is its `responseId`.

## Grok (xAI)

- It follows the documentation and has not been checked against the live API.
- **Output limit** excludes reasoning tokens.
- **Usage.** If xAI reports reasoning outside output tokens, the library adds it, so reasoning stays a subset of output. If the reported total does not show which it is, output is unknown.
- **Tools.** Grok enforces every tool schema. `Strict` only checks locally that the schema uses keywords it enforces.
- **Images** cannot be GIF.

## OpenRouter

- **Model IDs** look like `vendor/model` or `vendor/model:variant`. Aliases for the latest model start with `~`, as in `~openai/gpt-sol-latest`.
- **Prompt cache.** With `StableInstructions`, the library marks the cache for `anthropic/` and `qwen/` models, which cache only on request.
- **Tools and history.** Keep `Tools` on every request whose history contains tool calls.
- **PDF.** OpenRouter converts PDFs for models that cannot read them, possibly with a paid OCR engine.
- **Request ID** is the response `id` when no header is present.

## TypeSafe (Jev)

- It implements only `ai.Decider` and `ai.ModelLister`.
- Images and long input are behind "danger zone" headers. The library sends them only with `typesafe.NewWithOptions(cfg, typesafe.Options{AllowImages: true, LongContext: true})`; images are otherwise `unsupported`.
- Images must be PNG or JPEG. Jev rejects small ones: 288×288 was accepted, 256×256 was not.
- Pin a versioned model instead of an alias, because probabilities shift between versions.
