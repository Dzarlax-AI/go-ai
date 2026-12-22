package ai_test

import (
	"context"
	"errors"
	"math"
	"reflect"
	"strings"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/providers/gemini"
	"github.com/Dzarlax-AI/go-ai/providers/openai"
	"github.com/Dzarlax-AI/go-ai/providers/openrouter"
)

func embedder(name string, cfg ai.Config) ai.Embedder {
	switch name {
	case "openai":
		return openai.New(cfg)
	case "gemini":
		return gemini.New(cfg)
	}
	return openrouter.New(cfg)
}

var embedProviders = []string{"openai", "gemini", "openrouter"}

// embedReply answers two inputs with the vectors a and b, given as JSON arrays.
func embedReply(provider, a, b string) string {
	if provider == "gemini" {
		return `{"embeddings":[{"values":` + a + `},{"values":` + b + `}],"usageMetadata":{"promptTokenCount":5}}`
	}
	return `{"model":"m-1","data":[{"index":1,"embedding":` + b + `},{"index":0,"embedding":` + a + `}],"usage":{"prompt_tokens":5,"total_tokens":5}}`
}

func embedRequest() ai.EmbedRequest {
	return ai.EmbedRequest{Model: "m", Inputs: []string{"one", "two"}}
}

func TestEmbed(t *testing.T) {
	bodies := map[string]string{
		"openai":     `{"model":"m","input":["one","two"],"dimensions":2,"encoding_format":"float"}`,
		"openrouter": `{"model":"m","input":["one","two"],"dimensions":2,"encoding_format":"float"}`,
		"gemini": `{"requests":[{"model":"models/m","content":{"parts":[{"text":"one"}]},"embedContentConfig":{"outputDimensionality":2}},
		 {"model":"models/m","content":{"parts":[{"text":"two"}]},"embedContentConfig":{"outputDimensionality":2}}]}`,
	}
	urls := map[string]string{
		"openai":     "https://api.openai.com/v1/embeddings",
		"gemini":     "https://generativelanguage.googleapis.com/v1beta/models/m:batchEmbedContents",
		"openrouter": "https://openrouter.ai/api/v1/embeddings",
	}
	for _, name := range embedProviders {
		x := &exchange{reply: embedReply(name, `[1,2]`, `[3,4]`)}
		r := embedRequest()
		r.Dimensions = ptr(2)
		got, err := embedder(name, x.config("")).Embed(context.Background(), r)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		want := ai.EmbedResponse{Provider: name, Model: "m-1", RequestID: "req-1", Vectors: [][]float32{{1, 2}, {3, 4}},
			Usage: ai.Usage{InputTokens: ptr(5), TotalTokens: ptr(5)}}
		key, value := "Authorization", "Bearer secret-key"
		if name == "gemini" {
			want.Model, want.Usage.TotalTokens = "m", nil // the response names neither
			key, value = "X-Goog-Api-Key", "secret-key"
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s:\n got %+v\nwant %+v", name, got, want)
		}
		if !sameJSONText(t, x.body, bodies[name]) || x.url != urls[name] || x.requestHead.Get(key) != value || x.calls != 1 {
			t.Errorf("%s: %s %s, %d calls", name, x.url, x.body, x.calls)
		}
	}
	custom := &exchange{reply: embedReply("gemini", `[1]`, `[1]`)}
	if _, err := gemini.New(custom.config("https://proxy.invalid/v1/models/")).Embed(context.Background(), embedRequest()); err != nil ||
		custom.url != "https://proxy.invalid/v1/models/m:batchEmbedContents" || strings.Contains(custom.body, "embedContentConfig") {
		t.Errorf("%v %s %s", err, custom.url, custom.body)
	}
	inBody := &exchange{reply: `{"id":"gen-1","error":{"code":429,"message":"upstream secret"}}`}
	_, err := openrouter.New(inBody.config("")).Embed(context.Background(), embedRequest())
	if e := kindOf(t, err); e.Kind != "http" || e.StatusCode != 429 || !e.Retryable || strings.Contains(err.Error(), "secret") {
		t.Errorf("%+v", e)
	}
}

func TestEmbedPurpose(t *testing.T) {
	gem := func(text, config string) string {
		s := `{"model":"models/MODEL","content":{"parts":[{"text":"` + text + `"}]}` + config + `}`
		return `{"requests":[` + s + `,` + strings.Replace(s, `one"`, `two"`, 1) + `]}`
	}
	task := func(v string) string { return `,"taskType":"` + v + `"` }
	router := func(v string) string {
		return `{"model":"MODEL","input":["one","two"],"encoding_format":"float","input_type":"` + v + `"}`
	}
	for _, c := range []struct {
		provider, model string
		purpose         ai.EmbedPurpose
		body            string
	}{
		{"openrouter", "vendor/m", ai.EmbedQuery, router("search_query")},
		{"openrouter", "vendor/m", ai.EmbedDocument, router("search_document")},
		{"openrouter", "perplexity/m", ai.EmbedQuery, router("query")},
		{"openrouter", "perplexity/m", ai.EmbedDocument, router("document")},
		{"gemini", "gemini-embedding-001", ai.EmbedQuery, gem("one", task("RETRIEVAL_QUERY"))},
		{"gemini", "gemini-embedding-001", ai.EmbedDocument, gem("one", task("RETRIEVAL_DOCUMENT"))},
		{"gemini", "gemini-embedding-2", ai.EmbedQuery, gem("task: search result | query: one", "")},
		{"gemini", "gemini-embedding-2-preview", ai.EmbedDocument, gem("title: none | text: one", "")},
	} {
		x := &exchange{reply: embedReply(c.provider, `[1]`, `[1]`)}
		r := embedRequest()
		r.Model, r.Purpose = c.model, c.purpose
		if _, err := embedder(c.provider, x.config("")).Embed(context.Background(), r); err != nil {
			t.Fatalf("%s %s: %v", c.model, c.purpose, err)
		}
		// The second gemini request differs from the first only in its input.
		if !sameJSONText(t, x.body, strings.ReplaceAll(c.body, "MODEL", c.model)) {
			t.Errorf("%s %s: %s", c.model, c.purpose, x.body)
		}
		if r.Inputs[0] != "one" {
			t.Error("the request was changed")
		}
	}
	for _, name := range []string{"openai", "gemini"} {
		x := &exchange{}
		r := embedRequest()
		r.Purpose = ai.EmbedQuery
		if _, err := embedder(name, x.config("")).Embed(context.Background(), r); kindOf(t, err).Kind != "unsupported" || x.calls != 0 {
			t.Errorf("%s: %v, %d calls", name, err, x.calls)
		}
	}
}

// gemini-embedding-001 ignores embedContentConfig, so both settings must stand beside the content.
func TestEmbedOldGeminiSettings(t *testing.T) {
	x := &exchange{reply: embedReply("gemini", `[3,4]`, `[3,4]`)}
	r := ai.EmbedRequest{Model: "gemini-embedding-001", Inputs: []string{"one", "two"}, Dimensions: ptr(2), Purpose: ai.EmbedQuery}
	if _, err := gemini.New(x.config("")).Embed(context.Background(), r); err != nil || strings.Contains(x.body, "embedContentConfig") ||
		strings.Count(x.body, `"outputDimensionality":2`) != 2 || strings.Count(x.body, `"taskType":"RETRIEVAL_QUERY"`) != 2 {
		t.Errorf("%v %s", err, x.body)
	}
}

func TestEmbedNormalization(t *testing.T) {
	for _, c := range []struct {
		model string
		want  []float32
	}{
		{"gemini-embedding-001", []float32{0.6, 0.8}},
		{"gemini-embedding-2", []float32{3, 4}},
		{"text-embedding-004", []float32{3, 4}},
	} {
		x := &exchange{reply: embedReply("gemini", `[3,4]`, `[3,4]`)}
		r := embedRequest()
		r.Model = c.model
		got, err := gemini.New(x.config("")).Embed(context.Background(), r)
		if err != nil || !reflect.DeepEqual(got.Vectors, [][]float32{c.want, c.want}) {
			t.Errorf("%s: %+v %v", c.model, got.Vectors, err)
		}
	}
	full := "[" + strings.Repeat("1,", 3071) + "1]"
	x := &exchange{reply: embedReply("gemini", full, full)}
	r := embedRequest()
	r.Model = "gemini-embedding-001"
	got, err := gemini.New(x.config("")).Embed(context.Background(), r)
	if err != nil || got.Vectors[0][0] != 1 {
		t.Errorf("full size must be left alone: %v", err)
	}
	// Large values must not overflow while the norm is computed.
	x.reply = embedReply("gemini", `[3e38,0]`, `[0,1e-45]`)
	got, err = gemini.New(x.config("")).Embed(context.Background(), r)
	if err != nil || math.Abs(float64(got.Vectors[0][0])-1) > 1e-6 || math.Abs(float64(got.Vectors[1][1])-1) > 1e-6 {
		t.Errorf("%+v %v", got.Vectors, err)
	}
	x.reply = embedReply("gemini", `[1,0]`, `[0,0]`)
	got, err = gemini.New(x.config("")).Embed(context.Background(), r)
	if kindOf(t, err).Kind != "invalid_response" || got.Vectors != nil {
		t.Errorf("zero vector: %v", err)
	}
}

func TestEmbedInvalidResponses(t *testing.T) {
	for _, name := range embedProviders {
		replies := []string{`not json`, `{}`,
			embedReply(name, `[]`, `[]`), embedReply(name, `[1]`, `[1,2]`), embedReply(name, `[1]`, `[]`), embedReply(name, `null`, `[1]`),
			embedReply(name, `[null]`, `[1]`), embedReply(name, `["1"]`, `[1]`), embedReply(name, `[1e39]`, `[1]`), embedReply(name, `[NaN]`, `[1]`),
			embedReply(name, `"AAAA"`, `[1]`)}
		if name == "gemini" {
			replies = append(replies, `{"embeddings":[{"values":[1]}]}`, `{"embeddings":[{"values":[1]},{"values":[1]},{"values":[1]}]}`,
				`{"embeddings":[{"values":[1]},{}]}`)
		} else {
			for _, data := range []string{
				`{"index":0,"embedding":[1]}`,
				`{"index":0,"embedding":[1]},{"index":1,"embedding":[1]},{"index":2,"embedding":[1]}`,
				`{"index":0,"embedding":[1]},{"embedding":[1]}`,
				`{"index":0,"embedding":[1]},{"index":0,"embedding":[1]}`,
				`{"index":0,"embedding":[1]},{"index":2,"embedding":[1]}`,
				`{"index":-1,"embedding":[1]},{"index":0,"embedding":[1]}`,
				`{"index":0,"embedding":[1]},{"index":1}`,
			} {
				replies = append(replies, `{"data":[`+data+`]}`)
			}
		}
		for _, reply := range replies {
			x := &exchange{reply: reply}
			got, err := embedder(name, x.config("")).Embed(context.Background(), embedRequest())
			if e := kindOf(t, err); e.Kind != "invalid_response" || got.Vectors != nil {
				t.Errorf("%s %s: %v %+v", name, reply, err, got)
			}
		}
		x := &exchange{reply: embedReply(name, `[1]`, `[1]`)}
		r := embedRequest()
		r.Dimensions = ptr(2)
		if _, err := embedder(name, x.config("")).Embed(context.Background(), r); kindOf(t, err).Kind != "invalid_response" {
			t.Errorf("%s dimensions: %v", name, err)
		}
	}
}

func TestEmbedContract(t *testing.T) {
	for _, name := range embedProviders {
		x := &exchange{}
		e := embedder(name, x.config("https://fake.invalid"))
		check := func(kind string, r ai.EmbedRequest) {
			t.Helper()
			if _, err := e.Embed(context.Background(), r); kindOf(t, err).Kind != kind || x.calls != 0 {
				t.Errorf("%s: want %s, got %v, %d calls", name, kind, err, x.calls)
			}
		}
		for _, inputs := range [][]string{nil, {}, {""}, {"a", " \n"}, {"\xff"}, strings.Split(strings.Repeat("a", 2049), "")} {
			check("invalid_request", ai.EmbedRequest{Model: "m", Inputs: inputs})
		}
		check("invalid_request", ai.EmbedRequest{Model: "m", Inputs: []string{"a"}, Purpose: "other"})
		check("invalid_options", ai.EmbedRequest{Model: "m", Inputs: []string{"a"}, Dimensions: ptr(0)})
		check("invalid_options", ai.EmbedRequest{Model: "m", Inputs: []string{"a"}, Dimensions: ptr(-1)})
		check("configuration", ai.EmbedRequest{Inputs: []string{"a"}})
		check("configuration", ai.EmbedRequest{Model: "bad model", Inputs: []string{"a"}})
		if _, err := embedder(name, ai.Config{}).Embed(context.Background(), embedRequest()); kindOf(t, err).Kind != "configuration" {
			t.Errorf("%s: %v", name, err)
		}
		for _, status := range []int{401, 429, 500} {
			x.status, x.reply, x.calls = status, `{"error":{"message":"upstream secret"}}`, 0
			_, err := e.Embed(context.Background(), embedRequest())
			got := kindOf(t, err)
			if got.Kind != "http" || got.StatusCode != status || got.Retryable != (status != 401) || got.RequestID != "req-1" || x.calls != 1 || strings.Contains(err.Error(), "secret") {
				t.Errorf("%s %d: %+v, %d calls", name, status, got, x.calls)
			}
		}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if _, err := e.Embed(ctx, embedRequest()); !errors.Is(err, context.Canceled) {
			t.Errorf("%s: %v", name, err)
		}
		x.status, x.reply = 200, strings.Repeat(" ", 3<<20)+embedReply(name, `[1]`, `[1]`)
		if _, err := e.Embed(context.Background(), embedRequest()); err != nil {
			t.Errorf("%s large response: %v", name, err)
		}
		x.reply = strings.Repeat(" ", 64<<20) + embedReply(name, `[1]`, `[1]`)
		if _, err := e.Embed(context.Background(), embedRequest()); kindOf(t, err).Kind != "response_too_large" {
			t.Errorf("%s: %v", name, err)
		}
	}
}
