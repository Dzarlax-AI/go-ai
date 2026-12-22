package ai_test

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/providers/anthropic"
	"github.com/Dzarlax-AI/go-ai/providers/deepseek"
	"github.com/Dzarlax-AI/go-ai/providers/gemini"
	"github.com/Dzarlax-AI/go-ai/providers/openai"
	"github.com/Dzarlax-AI/go-ai/providers/openrouter"
	"github.com/Dzarlax-AI/go-ai/providers/xai"
)

func generator(name string, cfg ai.Config) streamingProvider {
	switch name {
	case "openai":
		return openai.New(cfg)
	case "gemini":
		return gemini.New(cfg)
	case "anthropic":
		return anthropic.New(cfg)
	case "xai":
		return xai.New(cfg)
	case "deepseek":
		return deepseek.New(cfg)
	}
	return openrouter.New(cfg)
}

// TestMedia covers every provider and attachment: either the exact encoding of the user message or tool result, or
// "unsupported" without a request.
func TestMedia(t *testing.T) {
	file := func(name, mime string) []ai.File { return []ai.File{{Name: name, MIME: mime, Data: []byte("img")}} }
	pdf, mp3, wav, mp4, webm := file("a.pdf", "application/pdf"), file("", "audio/mpeg"), file("", "audio/wav"), file("", "video/mp4"), file("", "video/webm")
	png := []ai.Image{{MIME: "image/png", Data: []byte("img")}}
	gif := []ai.Image{{MIME: "image/gif", Data: []byte("img")}}
	user := func(f []ai.File, img []ai.Image) ai.Message {
		return ai.Message{Role: ai.RoleUser, Text: "t", Files: f, Images: img}
	}
	result := func(text string, isError bool, f []ai.File, img []ai.Image) ai.Message {
		return ai.Message{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Content: text, IsError: isError, Files: f, Images: img}}
	}
	const inline = `{"inlineData":{"mimeType":"%s","data":"aW1n"}}`
	gem := func(mime string) string {
		return `{"role":"user","parts":[` + strings.Replace(inline, "%s", mime, 1) + `,{"text":"t"}]}`
	}
	const orVideo = `{"role":"user","content":[{"type":"video_url","video_url":{"url":"data:%s;base64,aW1n"}},{"type":"text","text":"t"}]}`
	cases := []struct {
		name string
		m    ai.Message
		want map[string]string // absent means unsupported
	}{
		{"pdf", user(pdf, nil), map[string]string{
			"openai":     `{"role":"user","content":[{"type":"input_file","filename":"a.pdf","file_data":"data:application/pdf;base64,aW1n"},{"type":"input_text","text":"t"}]}`,
			"anthropic":  `{"role":"user","content":[{"type":"document","title":"a.pdf","source":{"type":"base64","media_type":"application/pdf","data":"aW1n"}},{"type":"text","text":"t"}]}`,
			"gemini":     `{"role":"user","parts":[{"inlineData":{"mimeType":"application/pdf","displayName":"a.pdf","data":"aW1n"}},{"text":"t"}]}`,
			"openrouter": `{"role":"user","content":[{"type":"file","file":{"filename":"a.pdf","file_data":"data:application/pdf;base64,aW1n"}},{"type":"text","text":"t"}]}`,
		}},
		{"mp3", user(mp3, nil), map[string]string{
			"openai":     `{"role":"user","content":[{"type":"input_audio","audio_url":"data:audio/mpeg;base64,aW1n"},{"type":"input_text","text":"t"}]}`,
			"gemini":     gem("audio/mpeg"),
			"openrouter": `{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"aW1n","format":"mp3"}},{"type":"text","text":"t"}]}`,
		}},
		{"wav", user(wav, nil), map[string]string{
			"openai":     `{"role":"user","content":[{"type":"input_audio","audio_url":"data:audio/wav;base64,aW1n"},{"type":"input_text","text":"t"}]}`,
			"gemini":     gem("audio/wav"),
			"openrouter": `{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"aW1n","format":"wav"}},{"type":"text","text":"t"}]}`,
		}},
		{"mp4", user(mp4, nil), map[string]string{"gemini": gem("video/mp4"), "openrouter": strings.Replace(orVideo, "%s", "video/mp4", 1)}},
		{"webm", user(webm, nil), map[string]string{"gemini": gem("video/webm"), "openrouter": strings.Replace(orVideo, "%s", "video/webm", 1)}},
		{"result", result("ok", false, pdf, png), map[string]string{
			"openai": `{"type":"function_call_output","call_id":"c1","output":[{"type":"input_text","text":"ok"},{"type":"input_file","filename":"a.pdf","file_data":"data:application/pdf;base64,aW1n"},{"type":"input_image","image_url":"data:image/png;base64,aW1n"}]}`,
			"anthropic": `{"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":[{"type":"text","text":"ok"},
			 {"type":"document","title":"a.pdf","source":{"type":"base64","media_type":"application/pdf","data":"aW1n"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"aW1n"}}]}]}`,
			"gemini": `{"role":"user","parts":[{"functionResponse":{"id":"c1","name":"look","response":{"output":"ok"},"parts":[{"inlineData":{"mimeType":"application/pdf","displayName":"a.pdf","data":"aW1n"}},{"inlineData":{"mimeType":"image/png","data":"aW1n"}}]}}]}`,
		}},
		{"error result without text", result("", true, nil, png), map[string]string{
			"openai":    `{"type":"function_call_output","call_id":"c1","output":[{"type":"input_text","text":"{\"error\":\"\"}"},{"type":"input_image","image_url":"data:image/png;base64,aW1n"}]}`,
			"deepseek":  `{"type":"function_call_output","call_id":"c1","output":[{"type":"input_text","text":"{\"error\":\"\"}"},{"type":"input_image","image_url":"data:image/png;base64,aW1n"}]}`,
			"anthropic": `{"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":[{"type":"text","text":"{\"error\":\"\"}"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"aW1n"}}]}]}`,
			"gemini":    `{"role":"user","parts":[{"functionResponse":{"id":"c1","name":"look","response":{"error":""},"parts":[{"inlineData":{"mimeType":"image/png","data":"aW1n"}}]}}]}`,
		}},
		{"result with only an image", result("", false, nil, gif), map[string]string{
			"openai":    `{"type":"function_call_output","call_id":"c1","output":[{"type":"input_image","image_url":"data:image/gif;base64,aW1n"}]}`,
			"deepseek":  `{"type":"function_call_output","call_id":"c1","output":[{"type":"input_image","image_url":"data:image/gif;base64,aW1n"}]}`,
			"anthropic": `{"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":[{"type":"image","source":{"type":"base64","media_type":"image/gif","data":"aW1n"}}]}]}`,
		}},
		{"audio result", result("ok", false, mp3, nil), nil},
	}
	field := map[string]string{"openai": "input", "xai": "input", "deepseek": "input", "gemini": "contents", "anthropic": "messages", "openrouter": "messages"}
	for _, provider := range []string{"openai", "xai", "deepseek", "gemini", "anthropic", "openrouter"} {
		for _, c := range cases {
			messages := []ai.Message{{Role: ai.RoleUser, Text: "hi"}, {Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "c1", Name: "look"}}}, c.m}
			if c.m.Role == ai.RoleUser {
				messages = []ai.Message{c.m}
			}
			x := &exchange{reply: "{}"}
			_, err := generator(provider, x.config("")).Generate(context.Background(), ai.Request{Model: "m", Messages: messages, Tools: []ai.Tool{{Name: "look"}}})
			want, supported := c.want[provider]
			if !supported {
				if kindOf(t, err).Kind != "unsupported" || x.calls != 0 {
					t.Errorf("%s %s: %v, %d calls", provider, c.name, err, x.calls)
				}
				continue
			}
			var body map[string]json.RawMessage
			var sent []json.RawMessage
			if json.Unmarshal([]byte(x.body), &body) != nil || json.Unmarshal(body[field[provider]], &sent) != nil {
				t.Fatalf("%s %s: %v %s", provider, c.name, err, x.body)
			}
			if got := string(sent[len(sent)-1]); !sameJSONText(t, got, want) {
				t.Errorf("%s %s:\n got %s\nwant %s", provider, c.name, got, want)
			}
		}
	}
	// Older Gemini models take media in user messages only.
	x := &exchange{}
	_, err := gemini.New(x.config("")).Generate(context.Background(), ai.Request{Model: "gemini-2.5-flash", Messages: []ai.Message{{Role: ai.RoleUser, Text: "hi"},
		{Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "c1", Name: "look"}}}, result("ok", false, nil, png)}, Tools: []ai.Tool{{Name: "look"}}})
	if kindOf(t, err).Kind != "unsupported" || x.calls != 0 {
		t.Error(err)
	}
}

func TestMediaLimits(t *testing.T) {
	pdf := ai.File{MIME: "application/pdf", Data: []byte("x")}
	nine := make([]ai.File, 9)
	for i := range nine {
		nine[i] = pdf
	}
	assistant := ai.Message{Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "c1", Name: "look"}}}
	hi := ai.Message{Role: ai.RoleUser, Text: "hi"}
	png := ai.Image{MIME: "image/png", Data: []byte("x")}
	for i, messages := range [][]ai.Message{
		{{Role: ai.RoleUser, Files: nine}},
		{{Role: ai.RoleUser, Files: []ai.File{{MIME: "text/html", Data: []byte("x")}}}},
		{{Role: ai.RoleUser, Files: []ai.File{{MIME: "application/pdf"}}}},
		{{Role: ai.RoleUser, Files: []ai.File{{MIME: "application/pdf", Name: "a\nb", Data: []byte("x")}}}},
		{hi, {Role: ai.RoleAssistant, Text: "x", Files: []ai.File{pdf}}},
		{{Role: ai.RoleUser, Files: nine[:5]}, assistant, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Files: nine[:4]}}},
		{{Role: ai.RoleUser, Images: []ai.Image{png, png, png, png, png}}, assistant, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Images: []ai.Image{png, png, png, png}}}},
	} {
		x := &exchange{}
		_, err := openai.New(x.config("")).Generate(context.Background(), ai.Request{Model: "m", Messages: messages, Tools: []ai.Tool{{Name: "look"}}})
		if kindOf(t, err).Kind != "invalid_request" || x.calls != 0 {
			t.Errorf("case %d: %v", i, err)
		}
	}
	x := &exchange{reply: `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}`}
	c := openai.New(x.config(""))
	big := func(size int) error {
		_, err := c.Generate(context.Background(), ai.Request{Model: "m", Messages: []ai.Message{{Role: ai.RoleUser, Files: []ai.File{{MIME: "application/pdf", Data: make([]byte, size)}}}}})
		return err
	}
	if err := big(23 << 20); err != nil {
		t.Errorf("23 MiB must fit: %v", err)
	}
	if err := big(25 << 20); kindOf(t, err).Kind != "request_too_large_or_invalid" || x.calls != 1 {
		t.Errorf("25 MiB: %v", err)
	}
}

func TestDecideFiles(t *testing.T) {
	r := ai.DecisionRequest{Model: "m", Input: "t", Questions: questions[:1], Files: []ai.File{
		{MIME: "application/pdf", Data: []byte("img")}, {MIME: "audio/wav", Data: []byte("img")}, {MIME: "video/mp4", Data: []byte("img")}}}
	for _, name := range decideProviders {
		x := &exchange{reply: "{}"}
		_, err := decider(name, x.config("")).Decide(context.Background(), r)
		if name != "gemini" {
			if kindOf(t, err).Kind != "unsupported" || x.calls != 0 {
				t.Errorf("%s: %v", name, err)
			}
			continue
		}
		var body struct{ Input json.RawMessage }
		if err := json.Unmarshal([]byte(x.body), &body); err != nil {
			t.Fatal(err)
		}
		if !sameJSONText(t, string(body.Input), `[{"type":"document","mime_type":"application/pdf","data":"aW1n"},{"type":"audio","mime_type":"audio/wav","data":"aW1n"},{"type":"video","mime_type":"video/mp4","data":"aW1n"},{"type":"text","text":"t"}]`) {
			t.Errorf("%s", body.Input)
		}
	}
}

// TestMediaEdges covers the parts of attachments that a wrong encoding would not reveal elsewhere.
func TestMediaEdges(t *testing.T) {
	ctx := context.Background()
	pdf := ai.File{MIME: "application/pdf", Data: []byte("img")}
	png := ai.Image{MIME: "image/png", Data: []byte("img")}
	mixed := ai.Request{Model: "m", StableInstructions: "s", Messages: []ai.Message{{Role: ai.RoleUser, Files: []ai.File{pdf}, Images: []ai.Image{png}},
		{Role: ai.RoleAssistant, Text: "ok"}, {Role: ai.RoleUser, Files: []ai.File{pdf}}}}
	for name, want := range map[string]string{
		"anthropic": `[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"aW1n"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"aW1n"}}]},
		 {"role":"assistant","content":[{"type":"text","text":"ok"}]},{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"aW1n"},"cache_control":{"type":"ephemeral"}}]}]`,
		"openai": `[{"role":"user","content":[{"type":"input_file","filename":"document.pdf","file_data":"data:application/pdf;base64,aW1n"},{"type":"input_image","image_url":"data:image/png;base64,aW1n"}]},
		 {"role":"assistant","content":"ok"},{"role":"user","content":[{"type":"input_file","filename":"document.pdf","file_data":"data:application/pdf;base64,aW1n"}]}]`,
	} {
		x := &exchange{reply: "{}"}
		_, _ = generator(name, x.config("")).Stream(ctx, mixed, nil)
		var body map[string]json.RawMessage
		if err := json.Unmarshal([]byte(x.body), &body); err != nil {
			t.Fatal(err)
		}
		got := string(body["messages"]) + string(body["input"])
		if !sameJSONText(t, got, want) {
			t.Errorf("%s:\n got %s\nwant %s", name, got, want)
		}
	}
	// Claude reasoning stays bound to the attachments before it.
	x := &exchange{reply: `{"stop_reason":"end_turn","content":[{"type":"thinking","thinking":"","signature":"sig"},{"type":"text","text":"ok"}]}`}
	c := anthropic.New(x.config(""))
	first := ai.Message{Role: ai.RoleUser, Files: []ai.File{pdf}}
	resp, err := c.Generate(ctx, ai.Request{Model: "m", Messages: []ai.Message{first}})
	if err != nil {
		t.Fatal(err)
	}
	for _, data := range []string{"img", "other"} {
		first.Files = []ai.File{{MIME: "application/pdf", Data: []byte(data)}}
		_, err := c.Generate(ctx, ai.Request{Model: "m", Messages: []ai.Message{first, resp.Message, {Role: ai.RoleUser, Text: "go on"}}})
		if err != nil || strings.Contains(x.body, `"sig"`) != (data == "img") {
			t.Errorf("%s: %v %s", data, err, x.body)
		}
	}
	bad := ai.File{MIME: "application/pdf", Name: strings.Repeat("x", 256), Data: []byte("x")}
	_, err = c.Generate(ctx, ai.Request{Model: "m", Messages: []ai.Message{{Role: ai.RoleUser, Files: []ai.File{bad}}}})
	if kindOf(t, err).Kind != "invalid_request" {
		t.Error(err)
	}
	g := gemini.New((&exchange{reply: `{"answers":{"urgent":{"type":"noul","noul":0.5}}}`}).config(""))
	if _, err := g.Decide(ctx, ai.DecisionRequest{Model: "m", Questions: questions[:1], Files: []ai.File{bad}}); kindOf(t, err).Kind != "invalid_request" {
		t.Error(err)
	}
	if _, err := g.Decide(ctx, ai.DecisionRequest{Model: "m", Questions: questions[:1], Files: []ai.File{pdf}}); err != nil {
		t.Errorf("a file alone is enough: %v", err)
	}
}
