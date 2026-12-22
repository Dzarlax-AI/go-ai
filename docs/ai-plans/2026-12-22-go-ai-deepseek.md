# DeepSeek provider (v0.10)

**Status: implemented on `feat/deepseek`; checked live on 2026-12-22**

## Goal

`providers/deepseek` implements `ai.Provider` and `ai.Streamer` with everything the current DeepSeek models offer within the library's contracts. Sources: the [DeepSeek API documentation](https://api-docs.deepseek.com/), read on 2026-12-22.

## Protocol

DeepSeek offers Chat Completions, a Claude-compatible Messages API and a Responses API. The Responses API is used:

| | Responses | Chat Completions | Messages |
|---|---|---|---|
| JSON Schema output | yes | JSON mode only | no |
| images in tool results | yes | yes | yes |
| web tools, citations | character ranges | character ranges | per text block |
| code shared with other providers | `internal/responses` | — | — |

## Capabilities

| Capability | Result |
|---|---|
| text, streaming, usage, prompt caching (automatic) | yes |
| structured output | yes; keywords limited to those documented for strict functions |
| functions, parallel calls | yes; strict functions exist only in the beta Chat Completions API, so `unsupported` |
| reasoning | `none`, `low`, `high`, `max`; the API maps other efforts silently, so they are `unsupported` |
| images, also in tool results | `deepseek-flash` |
| web search | `deepseek_web_search` on `deepseek-flash`, `web_search` on `deepseek-v4-pro`; Flash ignores the latter, and the former is documented for Flash only |
| reading links (`web_fetch`) | `deepseek_read_url` on `deepseek-flash` |
| content review, user separation | `deepseek.Options` |
| PDF and other documents | no: they must be uploaded and stored first |
| OCR, speech, standalone search and fetch, fill-in-the-middle, prefix completion, conversation titles, deferred tools, hosted patch tool | no: outside the library's contracts |

## Behavior worth knowing

- Reasoning comes back as readable text. It stays in `Message.State`, never in `Text`, and is sent back, because the API requires it in conversations with tools. `State` with readable reasoning is larger and more sensitive than encrypted state.
- Parameters that the API accepts but ignores are `unsupported`: `Temperature` while thinking, with the web tools of `deepseek-flash` or with the content review; `required` with those web tools; images on `deepseek-v4-pro`.
- Waiting requests receive empty lines or comments, which the parsers skip.

## Answers from live checks

- Structured output accepts `$defs` and nullable types.
- History from another provider is accepted, except for turns with tool calls while thinking: those need their reasoning, whether or not the request declares tools. Without thinking they are accepted. The error is `invalid_history`; the library does not invent reasoning to get around it.
- `deepseek-v4-pro` searched, but returned no citations.
- With thinking on, the model sometimes skips reading a link and answers from memory.
- The content review accepts a schema.

## Execution record

Implemented by the lead. An independent review found that a cut-off turn lost its reasoning, which DeepSeek may require in the next request; its `State` is now kept. The review also led to documenting that `web_fetch` does nothing during a search with thinking, although DeepSeek accepts both, and that the output limit applies to each step.

The live run covered every provider except xAI, whose account had no credits. It also found that `gemini-embedding-001` ignored `Purpose` and `Dimensions`, that Gemini responses had no request ID, and that DeepSeek and OpenRouter report an unknown model with HTTP 400, and that two more Gemini models may think although thinking is off; all four are fixed.
