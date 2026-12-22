package ai_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

// The answers cite "yes", which has text of more bytes than characters before it.
const (
	claudeSearch = `{"id":"msg_1","role":"assistant","model":"m-1","container":{"id":"cont_1"},"content":[
	 {"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"é"}},
	 {"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[{"type":"web_search_result","url":"https://a.example","encrypted_content":"enc"}]},
	 {"type":"text","text":"Sé: "},
	 {"type":"text","text":"yes","citations":[{"type":"web_search_result_location","url":"https://a.example","title":"A","encrypted_index":"i","cited_text":"src"}]}],
	 "stop_reason":"pause_turn","usage":{"input_tokens":1,"output_tokens":2}}`
	geminiSearch = `{"candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"text":"Sé: yes. No"}]},"groundingMetadata":{
	 "groundingChunks":[{"web":{"uri":"https://a.example","title":"A"}},{"web":{"uri":"https://b.example","title":"B"}},{"web":{"uri":"https://c.example"}}],
	 "groundingSupports":[{"segment":{"startIndex":5,"endIndex":9,"text":"yes."},"groundingChunkIndices":[0,1]}]}}],
	 "usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":2,"totalTokenCount":3}}`
	openRouterSearch = `{"id":"gen-1","model":"m-1","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"Sé: yes",
	 "annotations":[{"type":"url_citation","url_citation":{"url":"https://a.example","title":"A","content":"src","start_index":4,"end_index":7}}]}}]}`
	openAISearch = `{"id":"resp_1","status":"completed","model":"m-1","output":[
	 {"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"é"}},
	 {"type":"mcp_call","id":"mcp_1","name":"find","arguments":"{}","output":"x","content":"text"},
	 {"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"Sé: ","annotations":[]},{"type":"output_text","text":"é yes","annotations":[
	  {"type":"url_citation","url":"https://a.example","title":"A","start_index":2,"end_index":5},{"type":"url_citation","url":"https://b.example","start_index":2,"end_index":50}]}]}]}`
)

func TestCitations(t *testing.T) {
	for _, c := range []struct {
		provider, reply string
		want            []ai.Citation
	}{
		{"anthropic", claudeSearch, []ai.Citation{{URL: "https://a.example", Title: "A", CitedText: "src", Start: 5, End: 8}}},
		{"gemini", geminiSearch, []ai.Citation{{URL: "https://a.example", Title: "A", Start: 5, End: 9}, {URL: "https://b.example", Title: "B", Start: 5, End: 9}, {URL: "https://c.example"}}},
		{"openrouter", openRouterSearch, []ai.Citation{{URL: "https://a.example", Title: "A", CitedText: "src", Start: 5, End: 8}}},
		{"openai", openAISearch, []ai.Citation{{URL: "https://a.example", Title: "A", Start: 8, End: 11}, {URL: "https://b.example"}}},
		{"xai", openAISearch, []ai.Citation{{URL: "https://a.example", Title: "A", Start: 8, End: 11}, {URL: "https://b.example"}}},
		{"deepseek", openAISearch, []ai.Citation{{URL: "https://a.example", Title: "A", Start: 8, End: 11}, {URL: "https://b.example"}}},
		// A passage of the second part, one that moved, and one that is not there.
		{"gemini", `{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"thought","thought":true},{"text":"é "},{"text":"yes"}]},"groundingMetadata":{"groundingChunks":[{"web":{"uri":"u"}}],
		 "groundingSupports":[{"segment":{"partIndex":2,"startIndex":0,"endIndex":3,"text":"yes"},"groundingChunkIndices":[0,9]},{"segment":{"partIndex":7,"startIndex":90,"endIndex":93,"text":"yes"},"groundingChunkIndices":[0]},
		 {"segment":{"startIndex":0,"endIndex":2,"text":"other"},"groundingChunkIndices":[0]}]}}]}`,
			[]ai.Citation{{URL: "u", Start: 3, End: 6}, {URL: "u", Start: 3, End: 6}, {URL: "u"}}},
		// Only the position within the part fits, only the one within the answer, and neither, for a passage that occurs twice.
		{"gemini", `{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"yes "},{"text":"yes yes"}]},"groundingMetadata":{"groundingChunks":[{"web":{"uri":"u"}}],
		 "groundingSupports":[{"segment":{"partIndex":1,"startIndex":0,"endIndex":3,"text":"yes"},"groundingChunkIndices":[0]},{"segment":{"partIndex":1,"startIndex":8,"endIndex":11,"text":"yes"},"groundingChunkIndices":[0]},
		 {"segment":{"startIndex":1,"endIndex":4,"text":"yes"},"groundingChunkIndices":[0]}]}}]}`, []ai.Citation{{URL: "u", Start: 4, End: 7}, {URL: "u", Start: 8, End: 11}, {URL: "u"}}},
		// Malformed fields cost at most their citation.
		{"gemini", `{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"yes"}]},"groundingMetadata":{"groundingChunks":"x"}}]}`, nil},
		{"anthropic", `{"stop_reason":"end_turn","content":[{"type":"text","text":"abc","citations":[{"url":"u1","title":5}]},{"type":"text","text":"yes","citations":[{"url":"u2"}]}]}`,
			[]ai.Citation{{URL: "u1", Start: 0, End: 3}, {URL: "u2", Start: 3, End: 6}}},
		{"xai", `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"é[[1]](u)","annotations":[{"type":"url_citation","url":"u","title":"1","start_index":1,"end_index":9}]}]}]}`,
			[]ai.Citation{{URL: "u", Start: 2, End: 10}}},
	} {
		resp, err := generator(c.provider, (&exchange{reply: c.reply}).config("")).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x"})
		if err != nil || !reflect.DeepEqual(resp.Citations, c.want) {
			t.Errorf("%s: %v\n got %+v\nwant %+v", c.provider, err, resp.Citations, c.want)
		}
	}
}

func TestProviderTools(t *testing.T) {
	search := ai.ProviderTool{Type: ai.ProviderWebSearch}
	allowed := ai.ProviderTool{Type: ai.ProviderWebSearch, AllowedDomains: []string{"a.example"}}
	blocked := ai.ProviderTool{Type: ai.ProviderWebSearch, BlockedDomains: []string{"a.example"}}
	six := ai.ProviderTool{Type: ai.ProviderWebSearch, AllowedDomains: []string{"a.example", "b.example", "c.example", "d.example", "e.example", "f.example"}}
	fetch := ai.ProviderTool{Type: ai.ProviderWebFetch}
	fetchAllowed := ai.ProviderTool{Type: ai.ProviderWebFetch, AllowedDomains: []string{"a.example"}}
	code := ai.ProviderTool{Type: ai.ProviderCodeExecution}
	x := ai.ProviderTool{Type: ai.ProviderXSearch}
	mcp := ai.ProviderTool{Type: ai.ProviderMCP, MCP: &ai.MCPServer{Name: "docs", URL: "https://mcp.example/sse", AuthToken: "tok", AllowedTools: []string{"find"}}}
	sixDomains := `["a.example","b.example","c.example","d.example","e.example","f.example"]`
	for _, c := range []struct {
		name string
		tool ai.ProviderTool
		want map[string]string // the encoded tool; absent means unsupported
	}{
		{"search", search, map[string]string{"deepseek": `{"type":"deepseek_web_search"}`, "openai": `{"type":"web_search"}`, "xai": `{"type":"web_search"}`, "gemini": `{"googleSearch":{}}`,
			"anthropic": `{"type":"web_search_20250305","name":"web_search"}`, "openrouter": `{"type":"openrouter:web_search"}`}},
		{"allowed", allowed, map[string]string{"openai": `{"type":"web_search","filters":{"allowed_domains":["a.example"]}}`, "xai": `{"type":"web_search","filters":{"allowed_domains":["a.example"]}}`,
			"anthropic": `{"type":"web_search_20250305","name":"web_search","allowed_domains":["a.example"]}`, "openrouter": `{"type":"openrouter:web_search","parameters":{"allowed_domains":["a.example"]}}`}},
		{"blocked", blocked, map[string]string{"openai": `{"type":"web_search","filters":{"blocked_domains":["a.example"]}}`, "xai": `{"type":"web_search","filters":{"excluded_domains":["a.example"]}}`,
			"anthropic": `{"type":"web_search_20250305","name":"web_search","blocked_domains":["a.example"]}`, "openrouter": `{"type":"openrouter:web_search","parameters":{"excluded_domains":["a.example"]}}`}},
		{"six domains", six, map[string]string{"openai": `{"type":"web_search","filters":{"allowed_domains":` + sixDomains + `}}`,
			"anthropic": `{"type":"web_search_20250305","name":"web_search","allowed_domains":` + sixDomains + `}`, "openrouter": `{"type":"openrouter:web_search","parameters":{"allowed_domains":` + sixDomains + `}}`}},
		{"fetch", fetch, map[string]string{"deepseek": `{"type":"deepseek_read_url"}`, "gemini": `{"urlContext":{}}`, "anthropic": `{"type":"web_fetch_20250910","name":"web_fetch"}`}},
		{"fetch allowed", fetchAllowed, map[string]string{"anthropic": `{"type":"web_fetch_20250910","name":"web_fetch","allowed_domains":["a.example"]}`}},
		{"code", code, map[string]string{"openai": `{"type":"code_interpreter","container":{"type":"auto"}}`, "xai": `{"type":"code_interpreter"}`, "gemini": `{"codeExecution":{}}`,
			"anthropic": `{"type":"code_execution_20250825","name":"code_execution"}`}},
		{"x", x, map[string]string{"xai": `{"type":"x_search"}`}},
		{"mcp", mcp, map[string]string{"openai": `{"type":"mcp","server_label":"docs","server_url":"https://mcp.example/sse","authorization":"tok","allowed_tools":["find"],"require_approval":"never"}`,
			"xai":       `{"type":"mcp","server_label":"docs","server_url":"https://mcp.example/sse","authorization":"tok","allowed_tools":["find"]}`,
			"anthropic": `{"type":"mcp_toolset","mcp_server_name":"docs","default_config":{"enabled":false},"configs":{"find":{"enabled":true}}}`}},
	} {
		for _, provider := range []string{"openai", "xai", "deepseek", "gemini", "anthropic", "openrouter"} {
			ex := &exchange{reply: "{}"}
			_, err := generator(provider, ex.config("")).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", Tools: []ai.Tool{{Name: "look"}}, ProviderTools: []ai.ProviderTool{c.tool}})
			want, ok := c.want[provider]
			if !ok {
				if kindOf(t, err).Kind != "unsupported" || ex.calls != 0 {
					t.Errorf("%s %s: %v", provider, c.name, err)
				}
				continue
			}
			var body struct {
				Tools      []json.RawMessage
				ToolConfig json.RawMessage
				Servers    json.RawMessage `json:"mcp_servers"`
			}
			if json.Unmarshal([]byte(ex.body), &body) != nil || len(body.Tools) != 2 {
				t.Fatalf("%s %s: %v %s", provider, c.name, err, ex.body)
			}
			if !sameJSONText(t, string(body.Tools[1]), want) {
				t.Errorf("%s %s:\n got %s\nwant %s", provider, c.name, body.Tools[1], want)
			}
			if provider == "gemini" && !sameJSONText(t, string(body.ToolConfig), `{"includeServerSideToolInvocations":true,"functionCallingConfig":{"mode":"VALIDATED"}}`) {
				t.Errorf("gemini %s: %s", c.name, body.ToolConfig)
			}
			if provider == "anthropic" {
				beta := ex.requestHead.Get("anthropic-beta")
				if c.name == "mcp" {
					if beta != "mcp-client-2026-11-21" || !sameJSONText(t, string(body.Servers), `[{"type":"url","name":"docs","url":"https://mcp.example/sse","authorization_token":"tok"}]`) {
						t.Errorf("mcp: %q %s", beta, body.Servers)
					}
				} else if beta != "" || body.Servers != nil {
					t.Errorf("%s: %q %s", c.name, beta, body.Servers)
				}
			}
		}
	}
	// OpenAI's own search ignores blocked domains when it runs through OpenRouter.
	ex := &exchange{}
	_, err := generator("openrouter", ex.config("")).Generate(context.Background(), ai.Request{Model: "openai/m", Prompt: "x", ProviderTools: []ai.ProviderTool{blocked}})
	if kindOf(t, err).Kind != "unsupported" || ex.calls != 0 {
		t.Error(err)
	}
}

func TestProviderToolLimits(t *testing.T) {
	server := func(change func(*ai.MCPServer)) []ai.ProviderTool {
		s := ai.MCPServer{Name: "docs", URL: "https://mcp.example", AllowedTools: []string{"find"}}
		change(&s)
		return []ai.ProviderTool{{Type: ai.ProviderMCP, MCP: &s}}
	}
	search := func(allowed, blocked []string) []ai.ProviderTool {
		return []ai.ProviderTool{{Type: ai.ProviderWebSearch, AllowedDomains: allowed, BlockedDomains: blocked}}
	}
	one := server(func(*ai.MCPServer) {})
	for i, tools := range [][]ai.ProviderTool{
		{{Type: "shell"}}, {{Type: ai.ProviderMCP}}, {{Type: ai.ProviderWebSearch, MCP: one[0].MCP}},
		{{Type: ai.ProviderWebSearch}, {Type: ai.ProviderWebSearch}}, {one[0], one[0]},
		{{Type: ai.ProviderCodeExecution, AllowedDomains: []string{"a.example"}}},
		search([]string{}, nil), search([]string{strings.Repeat("a", 254)}, nil), server(func(s *ai.MCPServer) { s.URL = "https:///sse" }), server(func(s *ai.MCPServer) { s.URL = "https://mcp.example/#x" }),
		search([]string{"a.example"}, []string{"b.example"}), search([]string{"https://a.example"}, nil), search([]string{"*.example"}, nil), search([]string{""}, nil), search([]string{"а.example"}, nil),
		server(func(s *ai.MCPServer) { s.AllowedTools = nil }), server(func(s *ai.MCPServer) { s.AllowedTools = []string{" "} }),
		server(func(s *ai.MCPServer) { s.URL = "http://mcp.example" }), server(func(s *ai.MCPServer) { s.URL = "https://user:pass@mcp.example" }),
		server(func(s *ai.MCPServer) { s.Name = "a b" }), server(func(s *ai.MCPServer) { s.AuthToken = "a\nb" }),
	} {
		ex := &exchange{}
		_, err := generator("anthropic", ex.config("")).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", ProviderTools: tools})
		if kindOf(t, err).Kind != "invalid_request" || ex.calls != 0 {
			t.Errorf("case %d: %v", i, err)
		}
	}
	for _, c := range []struct {
		provider string
		mode     ai.ToolMode
		kind     string
	}{{"openai", ai.ToolNone, ""}, {"openai", ai.ToolRequired, "invalid_request"}, {"gemini", ai.ToolAuto, ""}, {"gemini", ai.ToolNone, "unsupported"}} {
		ex := &exchange{reply: "{}"}
		_, err := generator(c.provider, ex.config("")).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", ProviderTools: search(nil, nil), ToolChoice: ai.ToolChoice{Mode: c.mode}})
		if c.kind == "" && ex.calls != 1 || c.kind != "" && (kindOf(t, err).Kind != c.kind || ex.calls != 0) {
			t.Errorf("%+v: %v", c, err)
		}
		if strings.Contains(ex.body, "functionCallingConfig") {
			t.Errorf("no functions to configure: %s", ex.body)
		}
	}
	domains := func(n int) []ai.ProviderTool {
		var list []string
		for i := range n {
			list = append(list, fmt.Sprintf("d%d.example", i))
		}
		return search(list, nil)
	}
	for _, c := range []struct {
		provider string
		n, calls int
	}{{"xai", 5, 1}, {"openai", 100, 1}, {"openai", 101, 0}} {
		ex := &exchange{reply: "{}"}
		_, _ = generator(c.provider, ex.config("")).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", ProviderTools: domains(c.n)})
		if ex.calls != c.calls {
			t.Errorf("%+v: %d calls", c, ex.calls)
		}
	}
	// The token appears in no error.
	tools := server(func(s *ai.MCPServer) { s.AuthToken = "mcp-token" })
	for _, reply := range []string{`{"error":{"type":"invalid_request_error","message":"mcp-token"}}`, "mcp-token"} {
		for _, provider := range []string{"openai", "xai", "anthropic"} {
			_, err := generator(provider, (&exchange{status: 400, reply: reply}).config("")).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", ProviderTools: tools})
			if err == nil || strings.Contains(fmt.Sprintf("%v %+v", err, kindOf(t, err)), "mcp-token") {
				t.Errorf("%s: %v", provider, err)
			}
		}
	}
}

// TestProviderToolSize: results of provider tools are part of the answer, so it may be larger, also as one event.
func TestProviderToolSize(t *testing.T) {
	big := strings.Repeat("x", 5<<20)
	responses := `{"status":"completed","output":[{"type":"mcp_call","id":"m","output":"` + big + `"},{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}`
	claude := `{"type":"web_search_tool_result","tool_use_id":"s1","content":"` + big + `"}`
	for provider, c := range map[string]struct {
		plain  string
		events []string
	}{
		"openai":   {responses, []string{`{"type":"response.completed","response":` + responses + `}`}},
		"xai":      {responses, []string{`{"type":"response.completed","response":` + responses + `}`}},
		"deepseek": {responses, []string{`{"type":"response.completed","response":` + responses + `}`}},
		"gemini":   {`{"candidates":[{"finishReason":"STOP","content":{"parts":[{"toolResponse":{"x":"` + big + `"}},{"text":"ok"}]}}]}`, nil},
		"openrouter": {`{"choices":[{"finish_reason":"stop","message":{"content":"ok","annotations":[{"type":"file","x":"` + big + `"}]}}]}`,
			[]string{`{"choices":[{"delta":{"content":"ok","annotations":[{"type":"file","x":"` + big + `"}]},"finish_reason":"stop"}]}`, `[DONE]`}},
		"anthropic": {`{"stop_reason":"end_turn","content":[{"type":"server_tool_use","id":"s1","name":"web_search","input":{}},` + claude + `,{"type":"text","text":"ok"}]}`, []string{
			`{"type":"message_start","message":{"content":[]}}`, `{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"s1","name":"web_search","input":{}}}`, `{"type":"content_block_stop","index":0}`,
			`{"type":"content_block_start","index":1,"content_block":` + claude + `}`, `{"type":"content_block_stop","index":1}`, `{"type":"content_block_start","index":2,"content_block":{"type":"text","text":"ok"}}`,
			`{"type":"message_delta","delta":{"stop_reason":"end_turn"}}`, `{"type":"message_stop"}`}},
	} {
		if c.events == nil {
			c.events = []string{c.plain}
		}
		for _, tools := range [][]ai.ProviderTool{nil, {{Type: ai.ProviderWebSearch}}} {
			r := ai.Request{Model: "m", Prompt: "x", ProviderTools: tools}
			_, err := generator(provider, (&exchange{reply: c.plain}).config("")).Generate(context.Background(), r)
			_, streamErr := streamer(provider, func(*http.Request) io.Reader { return strings.NewReader(sse(c.events, "\n")) }).Stream(context.Background(), r, nil)
			if (err == nil) != (tools != nil) || (streamErr == nil) != (tools != nil) {
				t.Errorf("%s %v: %v, stream %v", provider, tools, err, streamErr)
			}
		}
	}
}

// TestProviderToolReplay: what the provider's tools left in an answer goes back unchanged.
func TestProviderToolReplay(t *testing.T) {
	for provider, c := range map[string]struct{ reply, field, item string }{
		"openai":   {openAISearch, "input", `{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"é"}}`},
		"xai":      {openAISearch, "input", `{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"é"}}`},
		"deepseek": {openAISearch, "input", `{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"é"}}`},
		"gemini": {`{"candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"toolCall":{"toolType":"GOOGLE_SEARCH","id":"t1"},"thoughtSignature":"s"},{"toolResponse":{"id":"t1"}},{"text":"yes"}]}}]}`, "contents",
			`{"toolCall":{"toolType":"GOOGLE_SEARCH","id":"t1"},"thoughtSignature":"s"}`},
	} {
		x := &exchange{reply: c.reply}
		p := generator(provider, x.config(""))
		user := ai.Message{Role: ai.RoleUser, Text: "x"}
		resp, err := p.Generate(context.Background(), ai.Request{Model: "m", Messages: []ai.Message{user}})
		if err != nil || len(resp.ToolCalls) != 0 {
			t.Fatal(provider, err, resp.ToolCalls)
		}
		_, _ = p.Generate(context.Background(), ai.Request{Model: "m", Messages: []ai.Message{user, resp.Message, user}})
		if !strings.Contains(canonical(t, x.body), canonical(t, c.item)) {
			t.Errorf("%s: %s", provider, x.body)
		}
	}
}

func canonical(t *testing.T, s string) string {
	t.Helper()
	var v any
	if err := json.Unmarshal([]byte(s), &v); err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(v)
	return string(b)
}

func TestClaudePause(t *testing.T) {
	ctx := context.Background()
	x := &exchange{}
	c := generator("anthropic", x.config(""))
	user := ai.Message{Role: ai.RoleUser, Text: "x"}
	ask := func(reply string, messages ...ai.Message) (ai.Response, error) {
		x.reply, x.body = reply, ""
		return c.Generate(ctx, ai.Request{Model: "m", Messages: messages, Tools: []ai.Tool{{Name: "look"}}, ProviderTools: []ai.ProviderTool{{Type: ai.ProviderCodeExecution}, {Type: ai.ProviderWebFetch}}})
	}
	type sent struct {
		Container string
		Messages  []struct {
			Role    string
			Content []struct{ Type, ID, Text string }
		}
	}
	shape := func() (container, out string) {
		var v sent
		if err := json.Unmarshal([]byte(x.body), &v); err != nil {
			t.Fatalf("%v %s", err, x.body)
		}
		for _, m := range v.Messages {
			out += m.Role[:1] + "("
			for _, b := range m.Content {
				out += b.Type + " "
			}
			out = strings.TrimSpace(out) + ") "
		}
		return v.Container, strings.TrimSpace(out)
	}
	expect := func(name, container, want string) {
		t.Helper()
		if gotContainer, got := shape(); got != want || gotContainer != container {
			t.Errorf("%s:\n got %q %s\nwant %q %s", name, gotContainer, got, container, want)
		}
	}
	const (
		openUse = `{"type":"server_tool_use","id":"s1","name":"web_fetch","input":{}}`
		done    = `{"type":"web_fetch_tool_result","tool_use_id":"s1","content":{}}`
		text    = `{"type":"text","text":"ok"}`
	)
	// A pause with nothing but an open call.
	paused, err := ask(`{"stop_reason":"pause_turn","container":{"id":"cont_1"},"content":[`+openUse+`]}`, user)
	if err != nil || paused.Status != ai.Incomplete || paused.IncompleteReason != ai.IncompletePaused || paused.Message.State == nil {
		t.Fatalf("%v %+v", err, paused)
	}
	final, err := ask(`{"stop_reason":"end_turn","container":{"id":"cont_1"},"content":[`+done+`,`+text+`]}`, user, paused.Message)
	if err != nil {
		t.Fatal(err)
	}
	expect("continued", "cont_1", "u(text) a(server_tool_use)")
	if _, err = ask(`{}`, user, paused.Message, final.Message, user); err != nil {
		t.Fatal(err)
	}
	expect("next turn", "", "u(text) a(server_tool_use) a(web_fetch_tool_result text) u(text)")
	// The user gave up on the paused turn, which has nothing else to send.
	if _, err = ask(`{}`, user, paused.Message, user); kindOf(t, err).Kind != "invalid_request" || x.body != "" {
		t.Error(err)
	}
	// An edited final answer cannot keep the result, so the open call goes too, and the empty pause is left out.
	edited := final.Message
	edited.Text = "changed"
	_, _ = ask(`{}`, user, paused.Message, edited, user)
	expect("edited after a pause", "", "u(text) a(text) u(text)")
	// So does a cut-off one, which has no State.
	cut, err := ask(`{"stop_reason":"max_tokens","content":[`+done+`,`+text+`]}`, user, paused.Message)
	if err != nil || cut.IncompleteReason != ai.IncompleteMaxOutputTokens {
		t.Fatalf("%v %+v", err, cut)
	}
	_, _ = ask(`{}`, user, paused.Message, cut.Message, user)
	expect("cut off after a pause", "", "u(text) a(text) u(text)")
	// Other providers leave the empty pause out as well.
	for _, provider := range []string{"openai", "xai", "deepseek", "gemini", "openrouter"} {
		z := &exchange{reply: "{}"}
		_, _ = generator(provider, z.config("")).Generate(ctx, ai.Request{Model: "m", Messages: []ai.Message{user, paused.Message, final.Message, user}})
		var body map[string][]json.RawMessage
		_ = json.Unmarshal([]byte(z.body), &body)
		if n := len(body["messages"]) + len(body["input"]) + len(body["contents"]); n != 3 {
			t.Errorf("%s: %s", provider, z.body)
		}
	}
	// Claude's tool and the caller's tool in one turn.
	mixed, err := ask(`{"stop_reason":"tool_use","container":{"id":"cont_2"},"content":[`+text+`,`+openUse+`,{"type":"tool_use","id":"c1","name":"look","input":{}}]}`, user)
	if err != nil || len(mixed.ToolCalls) != 1 {
		t.Fatal(err, mixed.ToolCalls)
	}
	result := ai.Message{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Content: "r"}}
	final, err = ask(`{"stop_reason":"end_turn","content":[`+done+`,`+text+`]}`, user, mixed.Message, result)
	if err != nil {
		t.Fatal(err)
	}
	expect("mixed", "cont_2", "u(text) a(text server_tool_use tool_use) u(tool_result)")
	_, _ = ask(`{}`, user, mixed.Message, result, final.Message, user)
	expect("after mixed", "", "u(text) a(text server_tool_use tool_use) u(tool_result) a(web_fetch_tool_result text) u(text)")
	// Text after the result ends the turn, so the open call is left out.
	_, _ = ask(`{}`, user, mixed.Message, result, user)
	expect("user text after the result", "", "u(text) a(text tool_use) u(tool_result text)")
	edited = final.Message
	edited.Text = "changed"
	_, _ = ask(`{}`, user, mixed.Message, result, edited, user)
	expect("edited answer", "", "u(text) a(text tool_use) u(tool_result) a(text) u(text)")
	// A call left open by an MCP server counts too.
	mcpOpen, err := ask(`{"stop_reason":"pause_turn","content":[`+text+`,{"type":"mcp_tool_use","id":"m1","name":"find","server_name":"docs","input":{}}]}`, user)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = ask(`{}`, user, mcpOpen.Message, user)
	expect("given up MCP call", "", "u(text) a(text) u(text)")
	// The result goes with its call if the turn before lost it, and that turn goes with the result.
	lost := mixed.Message
	lost.State = nil
	_, _ = ask(`{}`, user, lost, result, final.Message, user)
	expect("call lost in the turn before", "", "u(text) a(text tool_use) u(tool_result) a(text) u(text)")
	// A complete turn before it stays as it was.
	whole, err := ask(`{"stop_reason":"pause_turn","content":[`+openUse+`,`+done+`,`+text+`]}`, user)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = ask(`{}`, user, whole.Message, final.Message, user)
	expect("complete turn before a lost call", "", "u(text) a(server_tool_use web_fetch_tool_result text) a(text) u(text)")
	// Malformed pauses.
	for _, content := range []string{`{"type":"server_tool_use","id":"s1","name":"web_fetch"}`, `{"type":"tool_use","id":"c1","name":"look","input":{}}`} {
		if _, err = ask(`{"stop_reason":"pause_turn","content":[`+content+`]}`, user); kindOf(t, err).Kind != "invalid_response" {
			t.Error(content, err)
		}
	}
	// The sandbox is of no use without the tool that runs code, and is found behind a turn that cannot be replayed.
	_, _ = c.Generate(ctx, ai.Request{Model: "m", Messages: []ai.Message{user, mixed.Message, result}, Tools: []ai.Tool{{Name: "look"}}})
	expect("no code tool", "", "u(text) a(text server_tool_use tool_use) u(tool_result)")
	boxed, err := ask(`{"stop_reason":"pause_turn","container":{"id":"cont_3"},"content":[`+text+`]}`, user)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = ask(`{}`, user, boxed.Message, lost, result)
	expect("sandbox behind a lost turn", "cont_3", "u(text) a(text) a(text tool_use) u(tool_result)")
	// A pause that holds only thinking disappears with the thinking when the prefix changes.
	thought, err := ask(`{"stop_reason":"pause_turn","content":[{"type":"thinking","thinking":"","signature":"sig"}]}`, user)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = c.Generate(ctx, ai.Request{Model: "m", Instructions: "new", Messages: []ai.Message{user, thought.Message}})
	expect("thinking only", "", "u(text)")
	// A result without its call.
	_, _ = ask(`{}`, user, final.Message, user)
	expect("lost call", "", "u(text) a(text) u(text)")
	// Another provider cannot continue a paused turn.
	y := &exchange{}
	_, err = generator("openai", y.config("")).Generate(ctx, ai.Request{Model: "m", Messages: []ai.Message{user, paused.Message}})
	if kindOf(t, err).Kind != "invalid_request" || y.calls != 0 {
		t.Error(err)
	}
}
