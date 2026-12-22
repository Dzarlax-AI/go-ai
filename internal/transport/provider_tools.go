package transport

import (
	"net/url"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	ai "github.com/Dzarlax-AI/go-ai"
)

// maxToolResponse replaces MaxResponse when the provider runs tools, because their results are part of the answer.
const maxToolResponse = 16 << 20

// ResponseLimit is the response cap for r.
func ResponseLimit(r ai.Request) int64 {
	if len(r.ProviderTools) > 0 {
		return maxToolResponse
	}
	return MaxResponse
}

var domainName = regexp.MustCompile(`^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$`)

func validProviderTools(tools []ai.ProviderTool) bool {
	types, servers := map[ai.ProviderToolType]bool{}, map[string]bool{}
	for _, t := range tools {
		web := false
		switch t.Type {
		case ai.ProviderWebSearch, ai.ProviderWebFetch:
			web = true
		case ai.ProviderCodeExecution, ai.ProviderXSearch, ai.ProviderMCP:
		default:
			return false
		}
		if t.AllowedDomains != nil && len(t.AllowedDomains) == 0 {
			return false // a computed list that came out empty must not allow everything
		}
		domains := len(t.AllowedDomains) + len(t.BlockedDomains)
		if domains > 0 && (!web || len(t.AllowedDomains) > 0 && len(t.BlockedDomains) > 0) {
			return false
		}
		for _, list := range [][]string{t.AllowedDomains, t.BlockedDomains} {
			for _, d := range list {
				if len(d) > 253 || !domainName.MatchString(d) {
					return false
				}
			}
		}
		if (t.Type == ai.ProviderMCP) != (t.MCP != nil) {
			return false
		}
		if t.MCP == nil {
			if types[t.Type] {
				return false
			}
			types[t.Type] = true
			continue
		}
		if servers[t.MCP.Name] || !validServer(*t.MCP) {
			return false
		}
		servers[t.MCP.Name] = true
	}
	return true
}

func validServer(s ai.MCPServer) bool {
	u, err := url.Parse(s.URL)
	if err != nil || u.Scheme != "https" || u.Host == "" || u.User != nil || u.Fragment != "" {
		return false
	}
	if !toolName.MatchString(s.Name) || len(s.AllowedTools) == 0 || strings.ContainsFunc(s.AuthToken, unicode.IsControl) {
		return false
	}
	for _, t := range s.AllowedTools {
		if strings.TrimSpace(t) == "" || !utf8.ValidString(t) {
			return false
		}
	}
	return true
}

// ProviderTools describes the tools a provider can run.
type ProviderTools struct {
	Types map[ai.ProviderToolType]bool
	// MaxDomains bounds a domain filter. 0 means that there is no known bound, a negative value that there is no filter.
	MaxDomains int
}

// Check returns an "unsupported" error if tools need something else.
func (p ProviderTools) Check(provider string, tools []ai.ProviderTool) error {
	for _, t := range tools {
		domains := max(len(t.AllowedDomains), len(t.BlockedDomains))
		if !p.Types[t.Type] || p.MaxDomains != 0 && domains > max(p.MaxDomains, 0) {
			return Unsupported(provider)
		}
	}
	return nil
}

// pausedTurn reports whether m is an unfinished turn that carries nothing but State. Only Claude pauses turns.
func pausedTurn(provider string, m ai.Message) bool {
	_, ok := UnwrapState(provider, m.State)
	return ok && provider == "anthropic"
}

// CharIndex converts ranges of characters in a text to bytes. The zero value indexes an empty text.
type CharIndex struct {
	text  string
	marks []int // the byte offset of every markStep-th character
	n     int   // the number of characters, once indexed
}

const markStep = 256

func NewCharIndex(text string) *CharIndex { return &CharIndex{text: text} }

// Bytes returns 0, 0 if the range does not fit.
func (x *CharIndex) Bytes(start, end int) (int, int) {
	if start < 0 || end <= start {
		return 0, 0
	}
	if x.marks == nil {
		for i := range x.text {
			if x.n%markStep == 0 {
				x.marks = append(x.marks, i)
			}
			x.n++
		}
	}
	if end > x.n {
		return 0, 0
	}
	return x.offset(start), x.offset(end)
}

func (x *CharIndex) offset(char int) int {
	if char == x.n {
		return len(x.text)
	}
	i := x.marks[char/markStep]
	for range char % markStep {
		_, size := utf8.DecodeRuneInString(x.text[i:])
		i += size
	}
	return i
}
