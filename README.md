# go-ai

One small Go API for OpenAI, Gemini, Claude, Grok, DeepSeek and OpenRouter: text, streaming, structured JSON, tools, files, embeddings and decisions.

- **No surprises.** One call is at most one HTTP request: no hidden retries, redirects or tool loops.
- **Nothing dropped silently.** If a provider cannot do what you ask, you get an `unsupported` error before any request is sent.
- **Safe errors.** Errors carry a fixed code and never contain the provider's text.
- **No dependencies.** Go 1.25 or later and the standard library.

## Quick start

```sh
go get github.com/Dzarlax-AI/go-ai
```

```go
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/providers/openai"
)

func main() {
	client := openai.New(ai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	resp, err := client.Generate(context.Background(), ai.Request{
		Model:  "gpt-6-luna",
		Prompt: "Name three rivers in Norway.",
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.Text)
}
```

To change the provider, change the constructor and the model: `gemini.New`, `anthropic.New`, `xai.New`, `deepseek.New` or `openrouter.New`. The library never reads environment variables itself.

The [examples](examples/example_test.go) show text, structured JSON and a tool loop. They run without a key or network.

## What each provider supports

| | OpenAI | Gemini | Claude | Grok (xAI) | OpenRouter | DeepSeek |
|---|---|---|---|---|---|---|
| Text and streaming | yes | yes | yes | yes | yes | yes |
| Structured JSON | yes | yes | yes | yes | yes | yes |
| Your own tools | yes | yes | yes | yes | yes | yes |
| Reasoning control | yes | yes | yes | yes | yes | yes |
| Images | yes | yes | yes | yes | yes | Flash only |
| PDF | yes | yes | yes | no | yes | no |
| Audio | yes | yes | no | no | yes | no |
| Video | no | yes | no | no | yes | no |
| Web search | yes | yes | yes | yes | yes | yes |
| Embeddings | yes | yes | no | no | yes | no |
| Decisions | yes | yes | no | no | yes | no |
| List of models | yes | yes | yes | yes | yes | yes |

TypeSafe (Jev) supports decisions and the list of models, through `typesafe.New`.

The model you choose must support the feature too. The [guide](docs/guide.md) has the finer print, and [provider notes](docs/providers.md) list the quirks of each API.

## Common tasks

### Stream an answer

`Stream` reports progress to a callback and returns the same response as `Generate`:

```go
resp, err := client.Stream(ctx, req, func(e ai.Event) error {
	if e.Type == ai.EventText {
		fmt.Print(e.Text)
	}
	return nil
})
```

Streamed text is provisional: the answer can still end in an error or a refusal. [More on streaming](docs/guide.md#streaming)

### Get structured JSON

```go
resp, err := client.Generate(ctx, ai.Request{
	Model:  model,
	Prompt: "Which city hosted the 1952 Winter Olympics?",
	Schema: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`),
})
// resp.Text is {"city":"Oslo"}
```

Providers enforce different schema keywords. [Supported schemas](docs/guide.md#schemas)

### Continue a conversation

Append `Response.Message` unchanged, then the next message:

```go
messages = append(messages, resp.Message, ai.Message{Role: ai.RoleUser, Text: "And in summer?"})
resp, err = client.Generate(ctx, ai.Request{Model: model, Messages: messages})
```

`Message.State` holds data that the provider needs back, such as signed reasoning. Store it with the message, and do not edit, display or log it. [More on conversations](docs/guide.md#conversations)

### Let the model call your functions

1. Declare them in `Request.Tools`.
2. Run the calls in `Response.ToolCalls` yourself.
3. Append `Response.Message` and one tool message per call.
4. Call `Generate` again with the same `Tools`.

The [tool loop example](examples/example_test.go) shows all four steps. [More on tools](docs/guide.md#tools)

### Search the web

The provider runs these tools itself, only when you list them, and most cost extra:

```go
resp, err := client.Generate(ctx, ai.Request{
	Model:         model,
	Prompt:        "What changed in the latest Go release?",
	ProviderTools: []ai.ProviderTool{{Type: ai.ProviderWebSearch}},
})
for _, c := range resp.Citations {
	fmt.Println(c.Title, c.URL)
}
```

Fetching pages, running code, X search and MCP servers work the same way. [More on provider tools](docs/guide.md#provider-tools)

### Send images and files

```go
photo, err := os.ReadFile("receipt.jpg")
// ...
resp, err := client.Generate(ctx, ai.Request{
	Model: model,
	Messages: []ai.Message{{
		Role:   ai.RoleUser,
		Text:   "What is the total on this receipt?",
		Images: []ai.Image{{MIME: "image/jpeg", Data: photo}},
	}},
})
```

Use `Files` for PDF, audio and video. [Formats and limits](docs/guide.md#images-and-files)

### Create embeddings

```go
resp, err := embedder.Embed(ctx, ai.EmbedRequest{Model: model, Inputs: texts, Purpose: ai.EmbedDocument})
```

`resp.Vectors` has one vector per input, in the same order. [More on embeddings](docs/guide.md#embeddings)

### Ask closed questions

Decision models answer with probabilities instead of text:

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

[More on decisions](docs/guide.md#decisions)

### List the available models

```go
page, err := lister.ListModels(ctx, ai.ModelsRequest{})
```

`page.Models` holds the models that the provider reports for your key, with names, dates and limits where the provider reports them. [More on listing models](docs/guide.md#listing-models)

## Handle the result

Check `err` first, then `Response.Status`:

| Status | Meaning |
|---|---|
| `ai.Complete` | There is text, tool calls, or both. |
| `ai.Incomplete` | The answer was cut off; `IncompleteReason` says why. |
| `ai.Refusal` | The model or a filter refused. The refusal text is not exposed. |

Errors are `*ai.Error`. `Code` says what went wrong, for example `rate_limit`, `context_length` or `auth`, and `Retryable` whether another attempt can help. Retrying is up to you. [All codes and limits](docs/guide.md#errors-and-limits)

## Test your code

Package `aitest` is a scripted fake provider, so your tests need no network:

```go
fake := aitest.New(aitest.Reply("hi"), aitest.Fail(err))
```

It also fakes streams, tool calls, embeddings, decisions and model lists. [More on testing](docs/guide.md#testing)

## Status

Requests to every provider except Grok were checked against the live APIs on 2026-12-22. Grok, MCP servers, X search, video input and paused Claude turns follow the documentation only.

- [Guide](docs/guide.md): every feature in detail
- [Provider notes](docs/providers.md): defaults and quirks
- [Changelog](CHANGELOG.md) and [roadmap](docs/roadmap.md)

Licensed under the [MIT License](LICENSE).
