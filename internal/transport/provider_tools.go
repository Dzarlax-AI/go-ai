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

// ByteRange converts a range of characters in text to bytes. It returns 0, 0 if the range does not fit.
func ByteRange(text string, start, end int) (int, int) {
	if start < 0 || end <= start {
		return 0, 0
	}
	from, n := -1, 0
	for i := range text {
		if n == start {
			from = i
		}
		if n == end {
			return from, i
		}
		n++
	}
	if n == end && from >= 0 {
		return from, len(text)
	}
	return 0, 0
}
