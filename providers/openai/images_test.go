package openai

import (
	"context"
	"errors"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

const okBody = `{"status":"completed","output":[{"content":[{"type":"output_text","text":"ok"}]}]}`

var plainConversation = []ai.Message{
	{Role: ai.RoleUser, Text: "q"},
	{Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "c1", Name: "look", Arguments: []byte(`{}`)}, {ID: "c2", Name: "peek", Arguments: []byte(`{"a":1}`)}}},
	{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Content: "r1"}},
	{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c2", Content: "r2", IsError: true}},
	{Role: ai.RoleUser, Text: "next"},
}

func plainRequest() ai.Request {
	return ai.Request{Model: "m", Instructions: "sys", Messages: plainConversation, Tools: []ai.Tool{{Name: "look"}, {Name: "peek"}}}
}

// Requests without images keep their exact bytes (captured before image support existed).
func TestNoImagesBodyUnchanged(t *testing.T) {
	c := &capture{}
	if _, err := newClient(c, okBody).Generate(context.Background(), plainRequest()); err != nil {
		t.Fatal(err)
	}
	if c.raw != goldenPlain {
		t.Fatalf("body changed:\n%s", c.raw)
	}
}

func TestImageParts(t *testing.T) {
	c := &capture{}
	msgs := append([]ai.Message{}, plainConversation[:4]...)
	msgs = append(msgs,
		ai.Message{Role: ai.RoleUser, Text: "look at this", Images: []ai.Image{{MIME: "image/png", Data: []byte{1, 2}}, {MIME: "image/jpeg", Data: []byte{9}}}},
		ai.Message{Role: ai.RoleAssistant, Text: "seen"},
		ai.Message{Role: ai.RoleUser, Images: []ai.Image{{MIME: "image/webp", Data: []byte{1}}}})
	if _, err := newClient(c, okBody).Generate(context.Background(), ai.Request{Model: "m", Messages: msgs}); err != nil {
		t.Fatal(err)
	}
	if got := jsonOf(t, c.body["input"]); got != goldenImages {
		t.Fatal(got)
	}
}

func TestImageValidationAndCap(t *testing.T) {
	ok := ai.Image{MIME: "image/png", Data: []byte{1}}
	for name, msgs := range map[string][]ai.Message{
		"assistant":  {{Role: ai.RoleUser, Text: "q"}, {Role: ai.RoleAssistant, Text: "a", Images: []ai.Image{ok}}},
		"bad mime":   {{Role: ai.RoleUser, Images: []ai.Image{{MIME: "image/svg+xml", Data: []byte{1}}}}},
		"empty data": {{Role: ai.RoleUser, Images: []ai.Image{{MIME: "image/png"}}}},
		"nine":       {{Role: ai.RoleUser, Images: []ai.Image{ok, ok, ok, ok, ok, ok, ok, ok, ok}}},
	} {
		c := &capture{}
		_, err := newClient(c, okBody).Generate(context.Background(), ai.Request{Model: "m", Messages: msgs})
		var e *ai.Error
		if !errors.As(err, &e) || e.Kind != "invalid_request" || c.calls != 0 {
			t.Fatal(name, err, c.calls)
		}
	}
	c := &capture{}
	big := ai.Image{MIME: "image/jpeg", Data: make([]byte, 25<<20)}
	_, err := newClient(c, okBody).Generate(context.Background(), ai.Request{Model: "m", Messages: []ai.Message{{Role: ai.RoleUser, Text: "x", Images: []ai.Image{big}}}})
	var e *ai.Error
	if !errors.As(err, &e) || e.Kind != "request_too_large_or_invalid" || c.calls != 0 {
		t.Fatal(err, c.calls)
	}
}
