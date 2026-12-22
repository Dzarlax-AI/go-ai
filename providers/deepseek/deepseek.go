// Package deepseek implements DeepSeek's Responses API: text, structured output, conversations, function calling, images
// and web tools.
package deepseek

import (
	"context"
	"strings"
	"unicode/utf8"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/responses"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

const name = "deepseek"

const maxUserID = 512

// The API silently maps other efforts to the nearest of these, and has no strict mode for functions.
var api = responses.API{
	Name:          name,
	BaseURL:       "https://api.deepseek.com",
	Schema:        transport.DeepSeekSchema,
	NoStrictTools: true,
	Efforts:       map[ai.Effort]bool{ai.EffortNone: true, ai.EffortLow: true, ai.EffortHigh: true, ai.EffortMax: true},
	Media:         transport.Media{Results: true},
	Tools: transport.ProviderTools{Types: map[ai.ProviderToolType]bool{ai.ProviderWebSearch: true, ai.ProviderWebFetch: true},
		MaxDomains: -1},
	ToolTypes:     map[ai.ProviderToolType]string{ai.ProviderWebSearch: "deepseek_web_search", ai.ProviderWebFetch: "deepseek_read_url"},
	PlainThinking: true,
	IDHeader:      "x-ds-request-id",
}

// proAPI is the variant for DeepSeek V4 Pro, which has only the older web search.
var proAPI = func() responses.API {
	pro := api
	pro.Tools.Types = map[ai.ProviderToolType]bool{ai.ProviderWebSearch: true}
	pro.ToolTypes = nil
	return pro
}()

// Options turn on DeepSeek's own request settings.
type Options struct {
	// SafetyCheck has DeepSeek review the input and the output. A rejected request is a content_policy error; a rejected
	// answer is a refusal or incomplete with the reason content_filter. The review is billed as output.
	SafetyCheck bool
	// UserID separates your own users for content safety, caching and scheduling: up to 512 bytes, best limited to
	// [A-Za-z0-9_-]. Do not put personal data into it.
	UserID string
}

type Client struct {
	cfg  ai.Config
	opts Options
}

var (
	_ ai.Provider = (*Client)(nil)
	_ ai.Streamer = (*Client)(nil)
)

func New(cfg ai.Config) *Client { return NewWithOptions(cfg, Options{}) }

// NewWithOptions returns a client with the given options.
func NewWithOptions(cfg ai.Config, opts Options) *Client { return &Client{cfg: cfg, opts: opts} }

func (c *Client) Generate(ctx context.Context, r ai.Request) (ai.Response, error) {
	api, err := c.prepare(r)
	if err != nil {
		return ai.Response{Provider: name, Model: r.Model}, err
	}
	return api.Generate(ctx, c.cfg, r)
}

// Stream is Generate that also reports progress; see ai.Streamer.
func (c *Client) Stream(ctx context.Context, r ai.Request, on func(ai.Event) error) (ai.Response, error) {
	api, err := c.prepare(r)
	if err != nil {
		return ai.Response{Provider: name, Model: r.Model}, err
	}
	return api.Stream(ctx, c.cfg, r, on)
}

// prepare selects the API variant and rejects what DeepSeek would silently ignore.
func (c *Client) prepare(r ai.Request) (responses.API, error) {
	if len(c.opts.UserID) > maxUserID || !utf8.ValidString(c.opts.UserID) {
		return api, ai.NewError(name, "invalid_request", nil)
	}
	out, pro := api, strings.HasPrefix(r.Model, "deepseek-v4-pro")
	if pro {
		out = proAPI
	}
	// Safety review is documented for DeepSeek Flash only, and so are images.
	if pro && (c.opts.SafetyCheck || hasImages(r.Messages)) {
		return api, transport.Unsupported(name)
	}
	webTools := !pro && len(r.ProviderTools) > 0
	// Thinking is on by default. It fixes the temperature, and so do the web tools and the safety review.
	thinking := r.Reasoning == nil || r.Reasoning.Effort != ai.EffortNone
	if r.Temperature != nil && (thinking || webTools || c.opts.SafetyCheck) {
		return api, transport.Unsupported(name)
	}
	mode := r.ToolChoice.Mode
	if mode == ai.ToolRequired && (webTools || c.opts.SafetyCheck) || mode == ai.ToolForce && c.opts.SafetyCheck && !webTools {
		return api, transport.Unsupported(name)
	}
	out.Fields = map[string]any{}
	if c.opts.SafetyCheck {
		out.Fields["safety_check"] = map[string]any{"level": "high"}
	}
	if c.opts.UserID != "" {
		out.Fields["user"] = c.opts.UserID
	}
	return out, nil
}

func hasImages(messages []ai.Message) bool {
	for _, m := range messages {
		if len(m.Images) > 0 || m.ToolResult != nil && len(m.ToolResult.Images) > 0 {
			return true
		}
	}
	return false
}
