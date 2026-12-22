package anthropic

import (
	"encoding/base64"
	"strings"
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
	return ai.Request{Instructions: "sys", Messages: plainConversation, Tools: []ai.Tool{{Name: "look"}, {Name: "peek"}}}
}

// Requests without images keep their exact bytes (captured before image support existed).
func TestNoImagesBodyUnchanged(t *testing.T) {
	f := &rt{}
	if _, err := gen(t, f, plainRequest()); err != nil {
		t.Fatal(err)
	}
	if string(f.raw) != goldenPlain {
		t.Fatalf("body changed:\n%s", f.raw)
	}
	f = &rt{}
	r := plainRequest()
	r.StableInstructions = "persona"
	if _, err := gen(t, f, r); err != nil {
		t.Fatal(err)
	}
	if string(f.raw) != goldenPlainCached {
		t.Fatalf("cached body changed:\n%s", f.raw)
	}
}

var png = []byte{0x89, 'P', 'N', 'G', 1, 2, 3}

func TestImageBlocksAfterToolResults(t *testing.T) {
	msgs := append([]ai.Message{}, plainConversation[:4]...)
	msgs = append(msgs, ai.Message{Role: ai.RoleUser, Text: "look at this", Images: []ai.Image{{MIME: "image/png", Data: png}, {MIME: "image/jpeg", Data: []byte{9}}}})
	f := &rt{}
	if _, err := gen(t, f, ai.Request{Messages: msgs, Tools: []ai.Tool{{Name: "look"}, {Name: "peek"}}}); err != nil {
		t.Fatal(err)
	}
	m := f.body["messages"].([]any)
	if len(m) != 3 {
		t.Fatal(js(m))
	}
	b64 := base64.StdEncoding.EncodeToString(png)
	want := `{"content":[` +
		`{"content":"r1","tool_use_id":"c1","type":"tool_result"},` +
		`{"content":"r2","is_error":true,"tool_use_id":"c2","type":"tool_result"},` +
		`{"source":{"data":"` + b64 + `","media_type":"image/png","type":"base64"},"type":"image"},` +
		`{"source":{"data":"CQ==","media_type":"image/jpeg","type":"base64"},"type":"image"},` +
		`{"text":"look at this","type":"text"}],"role":"user"}`
	if got := js(m[2]); got != want {
		t.Fatal(got)
	}
}

func TestImageOnlyUserMessage(t *testing.T) {
	f := &rt{}
	msgs := []ai.Message{{Role: ai.RoleUser, Images: []ai.Image{{MIME: "image/webp", Data: []byte{1}}}}}
	if _, err := gen(t, f, ai.Request{Messages: msgs}); err != nil {
		t.Fatal(err)
	}
	want := `[{"content":[{"source":{"data":"AQ==","media_type":"image/webp","type":"base64"},"type":"image"}],"role":"user"}]`
	if got := js(f.body["messages"]); got != want {
		t.Fatal(got)
	}
}

func TestCacheMarkOnLastImageOrText(t *testing.T) {
	img := []ai.Image{{MIME: "image/gif", Data: []byte{1}}}
	for _, tc := range []struct {
		name, text, want string
	}{
		{"image last", "", `{"cache_control":{"type":"ephemeral"},"source":{"data":"AQ==","media_type":"image/gif","type":"base64"},"type":"image"}`},
		{"text last", "hi", `{"cache_control":{"type":"ephemeral"},"text":"hi","type":"text"}`},
	} {
		f := &rt{}
		msgs := []ai.Message{{Role: ai.RoleUser, Text: tc.text, Images: img}}
		if _, err := gen(t, f, ai.Request{StableInstructions: "persona", Messages: msgs}); err != nil {
			t.Fatal(tc.name, err)
		}
		content := f.body["messages"].([]any)[0].(map[string]any)["content"].([]any)
		if got := js(content[len(content)-1]); got != tc.want {
			t.Fatal(tc.name, got)
		}
		if n := strings.Count(string(f.raw), "cache_control"); n != 2 { // system + last block
			t.Fatal(tc.name, n)
		}
	}
}

func TestImageValidationAndCap(t *testing.T) {
	ok := ai.Image{MIME: "image/png", Data: []byte{1}}
	nine := make([]ai.Image, 9)
	for i := range nine {
		nine[i] = ok
	}
	for name, msgs := range map[string][]ai.Message{
		"assistant":  {{Role: ai.RoleUser, Text: "q"}, {Role: ai.RoleAssistant, Text: "a", Images: []ai.Image{ok}}},
		"bad mime":   {{Role: ai.RoleUser, Images: []ai.Image{{MIME: "image/svg+xml", Data: []byte{1}}}}},
		"empty data": {{Role: ai.RoleUser, Images: []ai.Image{{MIME: "image/png"}}}},
		"nine":       {{Role: ai.RoleUser, Images: nine}},
		"split nine": {{Role: ai.RoleUser, Images: nine[:5]}, {Role: ai.RoleAssistant, Text: "a"}, {Role: ai.RoleUser, Images: nine[:4]}, {Role: ai.RoleUser, Images: nine[:1]}},
		"nothing":    {{Role: ai.RoleUser}},
	} {
		f := &rt{}
		_, err := gen(t, f, ai.Request{Messages: msgs})
		if kind(err) != "invalid_request" || f.calls != 0 {
			t.Fatal(name, err, f.calls)
		}
	}
	f := &rt{}
	if _, err := gen(t, f, ai.Request{Messages: []ai.Message{{Role: ai.RoleUser, Images: nine[:8]}}}); err != nil {
		t.Fatal(err)
	}
	// Over the 32 MiB request cap: the existing error, nothing sent.
	f = &rt{}
	big := ai.Image{MIME: "image/jpeg", Data: make([]byte, 25<<20)} // ~33.3 MiB once base64-encoded
	_, err := gen(t, f, ai.Request{Messages: []ai.Message{{Role: ai.RoleUser, Text: "x", Images: []ai.Image{big}}}})
	if kind(err) != "request_too_large_or_invalid" || f.calls != 0 {
		t.Fatal(err, f.calls)
	}
}
