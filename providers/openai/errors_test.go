package openai

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

func call(t *testing.T, body string, r ai.Request) (ai.Response, error, string) {
	t.Helper()
	sent := ""
	client := &http.Client{Transport: fakeRoundTrip(func(req *http.Request) (*http.Response, error) {
		b, _ := io.ReadAll(req.Body)
		sent = string(b)
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}, nil
	})}
	out, err := New(ai.Config{APIKey: "test", HTTPClient: client}).Generate(context.Background(), r)
	return out, err, sent
}

func TestFailedResponseKeepsCause(t *testing.T) {
	for _, c := range []struct {
		code, want string
		status     int
		retry      bool
	}{
		{"server_error", ai.CodeServer, 500, true},
		{"rate_limit_exceeded", ai.CodeRateLimit, 429, true},
		{"invalid_prompt", ai.CodeInvalidRequest, 400, false},
		{"something_new", ai.CodeServer, 500, true},
	} {
		out, err, _ := call(t, `{"id":"resp_1","status":"failed","error":{"code":"`+c.code+`","message":"secret"},"output":[],"usage":{"input_tokens":3}}`, ai.Request{Model: "m", Prompt: "x"})
		var e *ai.Error
		if !errors.As(err, &e) || e.Kind != "http" || e.StatusCode != c.status || e.Code != c.want || e.Retryable != c.retry || e.RequestID != "resp_1" {
			t.Fatalf("%s: %+v", c.code, e)
		}
		if strings.Contains(err.Error(), "secret") || *out.Usage.InputTokens != 3 {
			t.Fatalf("%s: %v %+v", c.code, err, out.Usage)
		}
	}
}

func TestMaxEffortFineTunesAndCacheWrites(t *testing.T) {
	out, err, sent := call(t, `{"status":"completed","output":[{"content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":2,"cache_write_tokens":5}}}`,
		ai.Request{Model: "ft:gpt-4.1-mini:org::id", Prompt: "x", Reasoning: &ai.Reasoning{Effort: ai.EffortMax}})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(sent, `"reasoning":{"effort":"max"}`) || !strings.Contains(sent, `"model":"ft:gpt-4.1-mini:org::id"`) {
		t.Fatal(sent)
	}
	if *out.Usage.CacheWriteTokens != 5 || *out.Usage.CachedInputTokens != 2 {
		t.Fatalf("%+v", out.Usage)
	}
}
