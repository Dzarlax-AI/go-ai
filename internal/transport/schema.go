package transport

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"math/big"
	"sort"
	"strconv"
	"strings"
)

const MaxSchema = 120_000

// Dialect describes the JSON Schema subset one provider enforces.
type Dialect struct {
	// Closed requires a root object, closed objects and every property required; optional properties become nullable.
	Closed bool
	// Keywords are the constraint keywords the provider enforces, besides the common core.
	Keywords map[string]bool
	// Formats are the accepted values of "format".
	Formats map[string]bool
	// MaxMinItems limits minItems if positive.
	MaxMinItems int
	// NoRecursion rejects recursive references.
	NoRecursion bool
	// MaxEnum is the most values of one enum.
	MaxEnum int
}

func set(names ...string) map[string]bool {
	m := make(map[string]bool, len(names))
	for _, n := range names {
		m[n] = true
	}
	return m
}

var (
	// OpenAISchema is OpenAI strict structured output. OpenRouter uses it too, as the most common upstream subset.
	OpenAISchema = Dialect{Closed: true, MaxEnum: 1000,
		Keywords: set("pattern", "format", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minItems", "maxItems"),
		Formats:  set("date-time", "time", "date", "duration", "email", "hostname", "ipv4", "ipv6", "uuid")}
	// ClaudeSchema has no numeric or length constraints; the API accepts lengths but does not enforce them.
	ClaudeSchema = Dialect{Closed: true, MaxEnum: 500, MaxMinItems: 1, NoRecursion: true,
		Keywords: set("pattern", "format", "minItems"),
		Formats:  set("date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid")}
	// GeminiSchema omits keywords that Gemini silently ignores.
	GeminiSchema = Dialect{MaxEnum: 500,
		Keywords: set("format", "minimum", "maximum", "minItems", "maxItems"),
		Formats:  set("date-time", "date", "time")}
	// XAISchema omits multipleOf, which Grok accepts but does not enforce.
	XAISchema = Dialect{MaxEnum: 500,
		Keywords: set("pattern", "format", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minItems", "maxItems"),
		Formats: set("date", "time", "date-time", "duration", "email", "hostname", "ipv4", "ipv6", "uuid", "uri", "uri-reference",
			"uri-template", "json-pointer", "relative-json-pointer")}
	// DeepSeekSchema is the subset documented for strict functions; the one for structured output is not documented.
	DeepSeekSchema = Dialect{Closed: true, MaxEnum: 500,
		Keywords: set("pattern", "format", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"),
		Formats:  set("email", "hostname", "ipv4", "ipv6", "uuid")}
)

// keywordType is the JSON type each constraint keyword applies to.
var keywordType = map[string]string{
	"pattern": "string", "format": "string", "minLength": "string", "maxLength": "string",
	"minimum": "number", "maximum": "number", "exclusiveMinimum": "number", "exclusiveMaximum": "number", "multipleOf": "number",
	"minItems": "array", "maxItems": "array",
}

var coreKeywords = set("type", "properties", "required", "items", "enum", "description", "nullable", "additionalProperties", "anyOf")

const defsPrefix = "#/$defs/"

type normalizer struct {
	Dialect
	defs  map[string]any
	count int
}

// Schema converts a deliberately bounded JSON Schema subset to the provider's dialect, rejecting constructs the
// provider would not enforce. Annotations that constrain nothing (title, default, $schema) are dropped, and const
// becomes a one-value enum.
func Schema(raw json.RawMessage, d Dialect) (map[string]any, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	if len(raw) > MaxSchema {
		return nil, errors.New("schema too large")
	}
	root, ok := decodeObject(raw)
	if !ok {
		return nil, errors.New("invalid schema")
	}
	n := &normalizer{Dialect: d}
	delete(root, "$schema")
	if v, ok := root["$defs"]; ok {
		if n.defs, ok = v.(map[string]any); !ok {
			return nil, errors.New("invalid $defs")
		}
		delete(root, "$defs")
	}
	if _, ok := root["$ref"]; ok {
		return nil, errors.New("root must not be a reference")
	}
	if err := n.normalize(root, 0); err != nil {
		return nil, err
	}
	for name, v := range n.defs {
		def, ok := v.(map[string]any)
		if !ok || name == "" || strings.ContainsAny(name, "/~%") {
			return nil, errors.New("invalid $defs")
		}
		if err := n.normalize(def, 1); err != nil {
			return nil, err
		}
	}
	// Checked after normalization, which drops defaults: their values are data, not schemas.
	if n.NoRecursion && recursive(root, n.defs) {
		return nil, errors.New("recursive schema")
	}
	if d.Closed && root["type"] != "object" {
		return nil, errors.New("root must be object")
	}
	if len(n.defs) > 0 {
		root["$defs"] = n.defs
	}
	return root, nil
}

// recursive reports whether any schema can reach itself through references. The schemas must be normalized.
func recursive(root map[string]any, defs map[string]any) bool {
	const visiting, done = 1, 2
	state := map[string]int{}
	var visit func(name string, v any) bool
	var walk func(v any) bool
	walk = func(v any) bool {
		switch x := v.(type) {
		case map[string]any:
			if ref, ok := x["$ref"].(string); ok {
				if ref == "#" {
					return true
				}
				name := strings.TrimPrefix(ref, defsPrefix)
				if def, ok := defs[name]; ok && visit(name, def) {
					return true
				}
			}
			for k, c := range x {
				if _, values := c.([]any); k == "enum" && values {
					continue // values, not schemas; a property named "enum" holds an object instead
				}
				if walk(c) {
					return true
				}
			}
		case []any:
			for _, c := range x {
				if walk(c) {
					return true
				}
			}
		}
		return false
	}
	visit = func(name string, v any) bool {
		if state[name] != 0 {
			return state[name] == visiting
		}
		state[name] = visiting
		found := walk(v)
		state[name] = done
		return found
	}
	for name, def := range defs {
		if visit(name, def) {
			return true
		}
	}
	return walk(root)
}

func (n *normalizer) normalize(m map[string]any, depth int) error {
	n.count++
	if depth > 10 || n.count > 5000 {
		return errors.New("schema limit")
	}
	strict := n.Closed
	delete(m, "title")
	delete(m, "default")
	if c, ok := m["const"]; ok {
		if _, ok := m["enum"]; ok {
			return errors.New("const with enum")
		}
		m["enum"] = []any{c}
		delete(m, "const")
		if _, ok := m["type"]; !ok {
			m["type"] = scalarType(c)
		}
	}
	if d, ok := m["description"]; ok {
		if _, ok := d.(string); !ok {
			return errors.New("invalid description")
		}
	}
	if v, ok := m["$ref"]; ok {
		return n.reference(m, v)
	}
	for k := range m {
		if !coreKeywords[k] && !n.Keywords[k] {
			return errors.New("unsupported schema keyword")
		}
	}
	if alternatives, ok := m["anyOf"]; ok {
		if depth == 0 && strict {
			return errors.New("root must be object")
		}
		for k := range m {
			if k != "anyOf" && k != "description" {
				return errors.New("unsupported anyOf combination")
			}
		}
		a, ok := alternatives.([]any)
		if !ok || len(a) < 2 || len(a) > 500 {
			return errors.New("invalid anyOf")
		}
		for _, v := range a {
			child, ok := v.(map[string]any)
			if !ok {
				return errors.New("invalid anyOf variant")
			}
			if err := n.normalize(child, depth+1); err != nil {
				return err
			}
		}
		return nil
	}
	if v, ok := m["type"].(string); ok {
		m["type"] = strings.ToLower(v)
	} else if a, ok := m["type"].([]any); ok {
		for i, v := range a {
			s, ok := v.(string)
			if !ok {
				return errors.New("invalid type")
			}
			a[i] = strings.ToLower(s)
		}
	} else {
		return errors.New("missing type")
	}
	nullable, hasNullable := m["nullable"].(bool)
	if _, exists := m["nullable"]; exists && !hasNullable {
		return errors.New("invalid nullable")
	}
	delete(m, "nullable")
	if nullable {
		makeNullable(m)
	}
	typ, _ := m["type"].(string)
	types, _ := m["type"].([]any)
	if types != nil {
		if len(types) != 2 {
			return errors.New("unsupported union")
		}
		nullCount := 0
		for _, v := range types {
			s := v.(string)
			if s == "null" {
				nullCount++
			}
			if s != "null" {
				typ = s
			}
		}
		if nullCount != 1 {
			return errors.New("unsupported union")
		}
	}
	if e, ok := m["enum"]; ok {
		if a, ok := e.([]any); !ok || len(a) == 0 || len(a) > n.MaxEnum {
			return errors.New("invalid enum")
		}
	}
	switch typ {
	case "object", "array", "string", "number", "integer", "boolean", "null":
	default:
		return errors.New("unsupported type")
	}
	if err := n.constraints(m, typ); err != nil {
		return err
	}
	for _, k := range []string{"properties", "required", "additionalProperties"} {
		if _, ok := m[k]; ok && typ != "object" {
			return errors.New("object keyword on non-object")
		}
	}
	if _, ok := m["items"]; ok && typ != "array" {
		return errors.New("items on non-array")
	}
	if typ == "object" {
		p, ok := m["properties"].(map[string]any)
		if !ok {
			return errors.New("object needs properties")
		}
		required := map[string]bool{}
		if r, ok := m["required"]; ok {
			arr, ok := r.([]any)
			if !ok {
				return errors.New("invalid required")
			}
			for _, v := range arr {
				s, ok := v.(string)
				if !ok || p[s] == nil || required[s] {
					return errors.New("invalid required")
				}
				required[s] = true
			}
		}
		if ap, ok := m["additionalProperties"]; ok {
			b, ok := ap.(bool)
			if !ok {
				return errors.New("unsupported additionalProperties")
			}
			if !strict {
				m["additionalProperties"] = b
			}
		}
		keys := make([]string, 0, len(p))
		for k, v := range p {
			child, ok := v.(map[string]any)
			if !ok {
				return errors.New("invalid property")
			}
			if err := n.normalize(child, depth+1); err != nil {
				return err
			}
			if strict && !required[k] {
				makeNullable(child)
			}
			keys = append(keys, k)
		}
		if strict {
			sort.Strings(keys)
			m["required"] = keys
			m["additionalProperties"] = false
		}
	} else if typ == "array" {
		child, ok := m["items"].(map[string]any)
		if !ok {
			return errors.New("array needs items")
		}
		if err := n.normalize(child, depth+1); err != nil {
			return err
		}
	}
	return nil
}

// reference checks a local reference. Some providers reject keywords next to $ref, so a description is kept by
// wrapping the reference in anyOf.
func (n *normalizer) reference(m map[string]any, v any) error {
	ref, ok := v.(string)
	if !ok {
		return errors.New("invalid $ref")
	}
	if ref != "#" {
		name, local := strings.CutPrefix(ref, defsPrefix)
		if _, exists := n.defs[name]; !local || !exists {
			return errors.New("unresolved $ref")
		}
	}
	for k := range m {
		if k != "$ref" && k != "description" {
			return errors.New("unsupported $ref combination")
		}
	}
	if _, ok := m["description"]; ok {
		delete(m, "$ref")
		m["anyOf"] = []any{map[string]any{"$ref": ref}}
	}
	return nil
}

// constraints checks that constraint keywords fit the type and have usable values.
func (n *normalizer) constraints(m map[string]any, typ string) error {
	if typ == "integer" {
		typ = "number"
	}
	for k, want := range keywordType {
		v, ok := m[k]
		if !ok {
			continue
		}
		if typ != want {
			return errors.New("constraint on wrong type")
		}
		switch k {
		case "pattern":
			if _, ok := v.(string); !ok {
				return errors.New("invalid pattern")
			}
		case "format":
			if s, ok := v.(string); !ok || !n.Formats[s] {
				return errors.New("unsupported format")
			}
		case "minLength", "maxLength", "minItems", "maxItems":
			num, ok := v.(json.Number)
			if !ok {
				return errors.New("invalid limit")
			}
			i, ok := integral(num)
			if !ok || i < 0 || (k == "minItems" && n.MaxMinItems > 0 && i > int64(n.MaxMinItems)) {
				return errors.New("invalid limit")
			}
			m[k] = json.Number(strconv.FormatInt(i, 10))
		case "multipleOf":
			num, ok := v.(json.Number)
			if !ok {
				return errors.New("invalid multipleOf")
			}
			if f, err := num.Float64(); err != nil || f <= 0 {
				return errors.New("invalid multipleOf")
			}
		default:
			if _, ok := v.(json.Number); !ok {
				return errors.New("invalid limit")
			}
		}
	}
	return nil
}

// integral returns the value of a JSON number that is an integer in any notation, such as 1, 1.0 or 1e0.
func integral(num json.Number) (int64, bool) {
	if i, err := num.Int64(); err == nil {
		return i, true
	}
	// Bound the exponent first: exact arithmetic on 1e999999999 would need gigabytes.
	if i := strings.IndexAny(num.String(), "eE"); i >= 0 {
		if e, err := strconv.Atoi(num.String()[i+1:]); err != nil || e < -100 || e > 100 {
			return 0, false
		}
	}
	r, ok := new(big.Rat).SetString(num.String())
	if !ok || !r.IsInt() || !r.Num().IsInt64() {
		return 0, false
	}
	return r.Num().Int64(), true
}

// scalarType is the JSON Schema type of a decoded constant, or nil if it is not a scalar.
func scalarType(v any) any {
	switch x := v.(type) {
	case string:
		return "string"
	case bool:
		return "boolean"
	case json.Number:
		if _, err := x.Int64(); err == nil {
			return "integer"
		}
		return "number"
	case nil:
		return "null"
	}
	return nil
}

func makeNullable(m map[string]any) {
	if ref, ok := m["$ref"]; ok {
		delete(m, "$ref")
		m["anyOf"] = []any{map[string]any{"$ref": ref}, map[string]any{"type": "null"}}
		return
	}
	if variants, ok := m["anyOf"].([]any); ok {
		for _, v := range variants {
			if child, ok := v.(map[string]any); ok && isNullType(child["type"]) {
				return
			}
		}
		m["anyOf"] = append(variants, map[string]any{"type": "null"})
		return
	}
	if e, ok := m["enum"].([]any); ok {
		found := false
		for _, v := range e {
			if v == nil {
				found = true
			}
		}
		if !found {
			m["enum"] = append(e, nil)
		}
	}
	switch t := m["type"].(type) {
	case string:
		if t != "null" {
			m["type"] = []any{t, "null"}
		}
	case []any:
		for _, x := range t {
			if x == "null" {
				return
			}
		}
		m["type"] = append(t, "null")
	}
}

func isNullType(v any) bool { s, ok := v.(string); return ok && s == "null" }

// decodeObject decodes a JSON object keeping numbers as json.Number, so forwarded values are not rounded.
func decodeObject(raw json.RawMessage) (map[string]any, bool) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var root map[string]any
	if dec.Decode(&root) != nil || root == nil || !atEOF(dec) {
		return nil, false
	}
	return root, true
}

// atEOF reports whether dec has no data left. Decoder.More is not enough: it returns false for a trailing ']' or '}'.
func atEOF(dec *json.Decoder) bool {
	_, err := dec.Token()
	return err == io.EOF
}
