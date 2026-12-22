package gemini

import (
	"context"
	"io"
	"net/http"
	"strings"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

type reply string

func (r reply) RoundTrip(*http.Request) (*http.Response, error) {
	return &http.Response{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(string(r)))}, nil
}

func TestRequestIDFromBody(t *testing.T) {
	const body = `{"responseId":"r-1","candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"hi"}]}}]}`
	client := func(s string) *Client {
		return New(ai.Config{APIKey: "k", HTTPClient: &http.Client{Transport: reply(s)}})
	}
	r := ai.Request{Model: "m", Prompt: "x"}
	got, err := client(body).Generate(context.Background(), r)
	streamed, streamErr := client("data: "+body+"\n\n").Stream(context.Background(), r, func(ai.Event) error { return nil })
	if err != nil || streamErr != nil || got.RequestID != "r-1" || streamed.RequestID != "r-1" {
		t.Fatal(err, streamErr, got, streamed)
	}
}
