package openrouter

import (
	"encoding/json"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

var plainConversation = []ai.Message{
	{Role: ai.RoleUser, Text: "q"},
	{Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "c1", Name: "look", Arguments: []byte(`{}`)}, {ID: "c2", Name: "peek", Arguments: []byte(`{"a":1}`)}}},
	{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Content: "r1"}},
	{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c2", Content: "r2", IsError: true}},
	{Role: ai.RoleUser, Text: "next"},
}

func plainRequest() ai.Request {
	return ai.Request{Model: "vendor/m", Instructions: "sys", Messages: plainConversation, Tools: []ai.Tool{{Name: "look"}, {Name: "peek"}}}
}

// Requests without images keep their exact bytes (captured before image support existed).
func TestNoImagesBodyUnchanged(t *testing.T) {
	_, err, rc := run(t, plainRequest(), 200, okResp)
	if err != nil {
		t.Fatal(err)
	}
	if rc.raw != goldenPlain {
		t.Fatalf("body changed:\n%s", rc.raw)
	}
}

func TestImageParts(t *testing.T) {
	msgs := append([]ai.Message{}, plainConversation[:4]...)
	msgs = append(msgs,
		ai.Message{Role: ai.RoleUser, Text: "look at this", Images: []ai.Image{{MIME: "image/png", Data: []byte{1, 2}}, {MIME: "image/jpeg", Data: []byte{9}}}},
		ai.Message{Role: ai.RoleAssistant, Text: "seen"},
		ai.Message{Role: ai.RoleUser, Images: []ai.Image{{MIME: "image/webp", Data: []byte{1}}}})
	_, err, rc := run(t, ai.Request{Model: "vendor/m", Messages: msgs}, 200, okResp)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(rc.body["messages"])
	if string(b) != goldenImages {
		t.Fatal(string(b))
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
		_, err, rc := run(t, ai.Request{Model: "vendor/m", Messages: msgs}, 200, okResp)
		if e, _ := err.(*ai.Error); e == nil || e.Kind != "invalid_request" || rc.calls != 0 {
			t.Fatal(name, err, rc.calls)
		}
	}
	big := ai.Image{MIME: "image/jpeg", Data: make([]byte, 25<<20)}
	_, err, rc := run(t, ai.Request{Model: "vendor/m", Messages: []ai.Message{{Role: ai.RoleUser, Text: "x", Images: []ai.Image{big}}}}, 200, okResp)
	if e, _ := err.(*ai.Error); e == nil || e.Kind != "request_too_large_or_invalid" || rc.calls != 0 {
		t.Fatal(err, rc.calls)
	}
}
