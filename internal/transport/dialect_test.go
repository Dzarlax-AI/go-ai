package transport

import (
	"encoding/json"
	"testing"
)

func TestDialects(t *testing.T) {
	prop := func(s string) string { return `{"type":"object","properties":{"a":` + s + `},"required":["a"]}` }
	all := map[string]Dialect{"openai": OpenAISchema, "claude": ClaudeSchema, "gemini": GeminiSchema, "xai": XAISchema, "deepseek": DeepSeekSchema}
	cases := []struct {
		name, schema string
		accept       string
	}{
		{"minimum", prop(`{"type":"integer","minimum":1}`), "openai gemini xai deepseek"},
		{"multipleOf", prop(`{"type":"number","multipleOf":2}`), "openai deepseek"},
		{"multipleOf zero", prop(`{"type":"number","multipleOf":0}`), ""},
		{"multipleOf negative", prop(`{"type":"number","multipleOf":-2}`), ""},
		{"negative minimum", prop(`{"type":"number","minimum":-2}`), "openai gemini xai deepseek"},
		{"pattern", prop(`{"type":"string","pattern":"^a$"}`), "openai claude xai deepseek"},
		{"maxLength", prop(`{"type":"string","maxLength":3}`), "openai xai"},
		{"date", prop(`{"type":"string","format":"date"}`), "openai claude gemini xai"},
		{"uri", prop(`{"type":"string","format":"uri"}`), "claude xai"},
		{"unknown format", prop(`{"type":"string","format":"color"}`), ""},
		{"minItems 1", prop(`{"type":"array","items":{"type":"string"},"minItems":1}`), "openai claude gemini xai"},
		{"minItems 2", prop(`{"type":"array","items":{"type":"string"},"minItems":2}`), "openai gemini xai"},
		{"minItems 1.0", prop(`{"type":"array","items":{"type":"string"},"minItems":1.0}`), "openai claude gemini xai"},
		{"maxItems 2e0", prop(`{"type":"array","items":{"type":"string"},"maxItems":2e0}`), "openai gemini xai"},
		{"minItems 1.5", prop(`{"type":"array","items":{"type":"string"},"minItems":1.5}`), ""},
		{"minItems huge", prop(`{"type":"array","items":{"type":"string"},"minItems":1e999999999}`), ""},
		{"ref in default", `{"type":"object","properties":{},"default":{"$ref":"#"}}`, "openai claude gemini xai deepseek"},
		{"ref in enum value", prop(`{"type":"object","properties":{},"enum":[{"$ref":"#"}]}`), "openai claude gemini xai deepseek"},
		{"recursion under a property named enum", prop(`{"type":"object","properties":{"enum":{"type":"array","items":{"$ref":"#"}}}}`), "openai gemini xai deepseek"},
		{"wrong type", prop(`{"type":"string","minimum":1}`), ""},
		{"bad value", prop(`{"type":"array","items":{"type":"string"},"minItems":-1}`), ""},
		{"ref", `{"type":"object","properties":{"a":{"$ref":"#/$defs/p"},"b":{"$ref":"#/$defs/p"}},"$defs":{"p":{"type":"string"}}}`, "openai claude gemini xai deepseek"},
		{"recursive def", `{"type":"object","properties":{"a":{"$ref":"#/$defs/n"}},"$defs":{"n":{"type":"object","properties":{"next":{"$ref":"#/$defs/n"}}}}}`, "openai gemini xai deepseek"},
		{"recursive root", prop(`{"type":"array","items":{"$ref":"#"}}`), "openai gemini xai deepseek"},
		{"missing def", prop(`{"$ref":"#/$defs/none"}`), ""},
		{"external ref", prop(`{"$ref":"https://example.invalid/s"}`), ""},
		{"ref sibling", `{"type":"object","properties":{"a":{"$ref":"#/$defs/p","type":"string"}},"$defs":{"p":{"type":"string"}}}`, ""},
		{"allOf", prop(`{"allOf":[{"type":"string"}]}`), ""},
	}
	for _, c := range cases {
		for name, d := range all {
			_, err := Schema(json.RawMessage(c.schema), d)
			want := false
			for _, a := range splitWords(c.accept) {
				want = want || a == name
			}
			if (err == nil) != want {
				t.Errorf("%s on %s: accepted=%v, want %v (%v)", c.name, name, err == nil, want, err)
			}
		}
	}
}

func splitWords(s string) (out []string) {
	word := ""
	for _, r := range s + " " {
		if r != ' ' {
			word += string(r)
		} else if word != "" {
			out, word = append(out, word), ""
		}
	}
	return out
}

func TestSchemaRewrites(t *testing.T) {
	raw := `{"$schema":"x","title":"T","type":"object","$defs":{"p":{"type":"object","title":"P","properties":{"n":{"type":"integer","default":1}}}},
"properties":{"title":{"const":"v"},"opt":{"$ref":"#/$defs/p"},"doc":{"$ref":"#/$defs/p","description":"d"}},"required":["title","doc"]}`
	s, err := Schema(json.RawMessage(raw), OpenAISchema)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(s)
	want := `{"$defs":{"p":{"additionalProperties":false,"properties":{"n":{"type":["integer","null"]}},"required":["n"],"type":"object"}},"additionalProperties":false,"properties":{"doc":{"anyOf":[{"$ref":"#/$defs/p"}],"description":"d"},"opt":{"anyOf":[{"$ref":"#/$defs/p"},{"type":"null"}]},"title":{"enum":["v"],"type":"string"}},"required":["doc","opt","title"],"type":"object"}`
	if string(b) != want {
		t.Fatalf("got  %s\nwant %s", b, want)
	}
}

func TestClassify(t *testing.T) {
	for _, c := range []struct {
		status     int
		body, want string
	}{
		{400, `{"error":{"code":"context_length_exceeded","message":"secret"}}`, "context_length"},
		{400, `{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 9 tokens > 8 maximum"}}`, "context_length"},
		{400, `{"type":"error","error":{"type":"invalid_request_error","message":"messages.1.content.0: block is bound to a different conversation"}}`, "invalid_history"},
		{400, `{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"Function call is missing a thought_signature"}}`, "invalid_history"},
		{400, `{"error":{"code":400,"status":"INVALID_ARGUMENT","details":[{"reason":"API_KEY_INVALID"}]}}`, "auth"},
		{400, `{"error":{"code":"invalid_json_schema"}}`, "invalid_schema"},
		{400, `{"error":{"code":400,"metadata":{"error_type":"content_policy_violation"}}}`, "content_policy"},
		{400, `{"code":"x","error":"This model's maximum context length is 5"}`, "context_length"},
		{400, `not json`, "invalid_request"},
		{429, `{"error":{"type":"insufficient_quota"}}`, "quota"},
		{429, ``, "rate_limit"},
		{402, ``, "quota"},
		{401, ``, "auth"},
		{403, ``, "permission"},
		{404, ``, "not_found"},
		{413, ``, "request_too_large"},
		{529, ``, "overloaded"},
		{500, `{"error":{"code":"brand_new_code"}}`, "server"},
		{302, ``, ""},
	} {
		if got := classify("any", c.status, []byte(c.body)); got != c.want {
			t.Errorf("%d %s: got %q, want %q", c.status, c.body, got, c.want)
		}
	}
}

func TestIntegralIsExact(t *testing.T) {
	for in, want := range map[string]int64{"0": 0, "1.0": 1, "1e0": 1, "1.5E1": 15, "100e-2": 1, "-2.0": -2, "9007199254740993.0": 9007199254740993} {
		if got, ok := integral(json.Number(in)); !ok || got != want {
			t.Errorf("%s: got %d %v", in, got, ok)
		}
	}
	for _, in := range []string{"1.5", "1e-1", "1.0000000000000001", "9223372036854775808", "1e999999999", "1e-999999999", "1e99999999999999999999"} {
		if got, ok := integral(json.Number(in)); ok {
			t.Errorf("%s: accepted as %d", in, got)
		}
	}
}

// These phrases belong to one provider: elsewhere they must not change the meaning of an ordinary error.
func TestClassifyByProvider(t *testing.T) {
	for _, c := range []struct{ provider, message, want string }{
		{"deepseek", "Content Exists Risk", "content_policy"},
		{"deepseek", "The `reasoning_text` in the thinking mode must be passed back to the API. (request_id: x)", "invalid_history"},
		{"deepseek", "The supported API model names are a, b, but you passed c. (request_id: x)", "not_found"},
		{"openrouter", "no-such-model-1 is not a valid model ID", "not_found"},
	} {
		body, _ := json.Marshal(map[string]any{"error": map[string]any{"message": c.message, "code": 400}})
		if got := classify(c.provider, 400, body); got != c.want {
			t.Errorf("%s: got %q, want %q", c.message, got, c.want)
		}
		if got := classify("gemini", 400, body); got != "invalid_request" {
			t.Errorf("%s elsewhere: got %q", c.message, got)
		}
	}
}
