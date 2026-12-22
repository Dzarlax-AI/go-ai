// Package ai defines provider-neutral text, structured, conversation and tool-calling contracts.
package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"time"
)

type Provider interface {
	Generate(context.Context, Request) (Response, error)
}

// Streamer is implemented by providers that can report an answer while it is being generated.
type Streamer interface {
	// Stream is Generate that also calls on for each Event, in order and from the calling goroutine. It returns the
	// same Response and errors as Generate. An error from on stops the stream and is returned unchanged.
	//
	// Events are provisional: after some text the answer can still end in a refusal, an error or an incomplete
	// response. Only the returned Response is final, so run tool calls after Stream returns. A stream that breaks off
	// returns an Error of kind "stream_interrupted".
	Stream(ctx context.Context, r Request, on func(Event) error) (Response, error)
}

// EventType is the kind of an Event.
type EventType string

const (
	// EventText carries the next piece of answer text.
	EventText EventType = "text"
	// EventToolCall carries one complete tool call.
	EventToolCall EventType = "tool_call"
)

// Event reports progress of a streamed answer. Reasoning is never reported.
type Event struct {
	Type     EventType
	Text     string
	ToolCall *ToolCall
}

// Request describes one generation. Prompt is shorthand for a single user message and cannot be combined with Messages.
type Request struct {
	Purpose, Model, Prompt string
	// Instructions are system-level guidance sent through the provider's dedicated field.
	Instructions string
	// StableInstructions is system-level guidance that stays the same across requests (persona, rules), sent before
	// Instructions; the two are joined by a blank line. Providers with explicit prompt caching (Anthropic) mark the
	// prefix up to it, and the conversation, as cacheable; the others send the joined text as one system prompt and
	// rely on their automatic prefix caching; OpenRouter marks it for models that cache only on request (Claude, Qwen).
	// The text of a lone Prompt is not marked, because a one-off question would pay for a cache write that nothing reads.
	// Leave it empty to send no cache marks.
	StableInstructions string
	Messages           []Message
	Tools              []Tool
	// ProviderTools are tools the provider runs itself, such as web search. None are used unless listed here.
	ProviderTools   []ProviderTool
	ToolChoice      ToolChoice
	Reasoning       *Reasoning
	Schema          json.RawMessage
	Temperature     *float64
	MaxOutputTokens *int
}

// SystemText returns StableInstructions and Instructions joined by a blank line, for providers that take one system text.
func (r Request) SystemText() string {
	switch {
	case r.StableInstructions == "":
		return r.Instructions
	case r.Instructions == "":
		return r.StableInstructions
	}
	return r.StableInstructions + "\n\n" + r.Instructions
}

type Role string

const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// Message is one conversation turn. A user message carries Text, Images and/or Files; an assistant message carries Text and/or ToolCalls;
// a tool message carries ToolResult.
type Message struct {
	Role Role
	Text string
	// Images and Files are attached to a user message, sent before its Text. A message with attachments may have no Text.
	// Allowed only on RoleUser; see Image and File for the limits.
	Images     []Image `json:",omitempty"`
	Files      []File  `json:",omitempty"`
	ToolCalls  []ToolCall
	ToolResult *ToolResult
	// State is opaque provider data (reasoning items, thought signatures) that some providers require to be sent back
	// unchanged. Store it with the message and return it as is. It is used only by the provider that produced it and
	// only while Text and ToolCalls still match it; otherwise the turn is rebuilt from Text and ToolCalls. Claude also
	// binds its reasoning to the instructions, tools and messages before it: if those change, the reasoning is left out.
	State json.RawMessage `json:",omitempty"`
}

// Image is an image attached to a user message or a tool result. MIME is one of image/jpeg, image/png, image/webp or image/gif, and
// Data holds the raw encoded file (not base64). A request carries at most 8 images, and the whole serialized request
// must fit the library's 32 MiB cap; base64 makes attachments a third larger.
type Image struct {
	MIME string
	Data []byte
}

// File is a document, recording or video attached to a message. MIME is application/pdf, audio/mpeg, audio/wav, video/mp4
// or video/webm, and Data holds the raw file (not base64). Name is optional, at most 255
// bytes without control characters, and sent only where the provider has a field for it. A request carries at most 8 files. No
// provider accepts every type; one that a provider does not accept returns an "unsupported" error.
type File struct {
	Name, MIME string
	Data       []byte
}

// ToolCall is a model request to run a tool. Arguments is a JSON object.
type ToolCall struct {
	ID, Name  string
	Arguments json.RawMessage
}

// ToolResult returns a tool's output to the model. CallID matches ToolCall.ID.
type ToolResult struct {
	CallID, Content string
	IsError         bool
	// Images and Files (PDF only) are shown to the model together with Content. They count toward the request's limits.
	Images []Image `json:",omitempty"`
	Files  []File  `json:",omitempty"`
}

// Tool declares a function the model may call. Parameters is a JSON Schema object; an empty value means no parameters.
// Strict requests provider-enforced schema adherence and applies the same normalization as Request.Schema.
type Tool struct {
	Name, Description string
	Parameters        json.RawMessage
	Strict            bool
}

type ToolMode string

const (
	ToolAuto     ToolMode = "auto"
	ToolNone     ToolMode = "none"
	ToolRequired ToolMode = "required"
	// ToolForce requires a call to the tool named in ToolChoice.Name.
	ToolForce ToolMode = "tool"
)

// ToolChoice controls tool use. ToolRequired and ToolForce need Tools; ProviderTools alone are not enough. The zero value leaves the provider default (auto when tools are present).
type ToolChoice struct {
	Mode ToolMode
	Name string
}

type Effort string

const (
	EffortNone    Effort = "none"
	EffortMinimal Effort = "minimal"
	EffortLow     Effort = "low"
	EffortMedium  Effort = "medium"
	EffortHigh    Effort = "high"
	EffortXHigh   Effort = "xhigh"
	EffortMax     Effort = "max"
)

// Reasoning sets either a provider-neutral effort level or a token budget, not both. Readable reasoning is never
// returned in Response.Text or Message.Text; Message.State can contain signed reasoning blocks (for example Claude
// thinking) that providers require back unchanged.
type Reasoning struct {
	Effort       Effort
	BudgetTokens *int
}

type Status string

const (
	Complete   Status = "complete"
	Refusal    Status = "refusal"
	Incomplete Status = "incomplete"
)

type IncompleteReason string

const (
	IncompleteMaxOutputTokens IncompleteReason = "max_output_tokens"
	IncompleteContentFilter   IncompleteReason = "content_filter"
	// IncompletePaused means that the provider interrupted a long turn of its own tools (Claude). To continue, send the
	// same request with Response.Message appended unchanged; repeat while the answer is paused.
	IncompletePaused IncompleteReason = "paused"
	IncompleteOther  IncompleteReason = "other"
)

// CachedInputTokens (cache reads) and CacheWriteTokens are subsets of InputTokens, and ReasoningTokens a subset of
// OutputTokens. Nil means unknown.
type Usage struct {
	InputTokens       *int `json:"input_tokens,omitempty"`
	OutputTokens      *int `json:"output_tokens,omitempty"`
	TotalTokens       *int `json:"total_tokens,omitempty"`
	CachedInputTokens *int `json:"cached_input_tokens,omitempty"`
	CacheWriteTokens  *int `json:"cache_write_tokens,omitempty"`
	ReasoningTokens   *int `json:"reasoning_tokens,omitempty"`
}

// Response is the result of one generation. A complete response has Text, ToolCalls, or both. IncompleteReason is set
// only when Status is Incomplete. Message is the assistant turn to append to the conversation; it is empty for refusals
// and for incomplete responses without text, unless the reason is IncompletePaused.
type Response struct {
	Text, Provider, Model, FinishReason, RequestID string
	Status                                         Status
	IncompleteReason                               IncompleteReason
	// ToolCalls are calls for the caller to run. Calls that the provider ran itself are only in Message.State.
	ToolCalls []ToolCall
	// Citations are the sources that provider tools found.
	Citations []Citation
	Message   Message
	Usage     Usage
}

// Config configures a provider. A nil HTTPClient means a client with a 10-minute timeout, because reasoning models can
// take minutes to answer; use a context deadline for shorter limits.
type Config struct {
	APIKey, BaseURL string
	HTTPClient      *http.Client
}

// Error codes classify errors reported by a provider (Kind http). They are fixed values chosen by this library from
// the HTTP status and known provider identifiers, never upstream text. New codes may be added.
const (
	// CodeContextLength: the conversation does not fit the model's context window.
	CodeContextLength = "context_length"
	// CodeInvalidHistory: the provider rejected replayed reasoning or signatures (see Message.State).
	CodeInvalidHistory  = "invalid_history"
	CodeInvalidSchema   = "invalid_schema"
	CodeInvalidRequest  = "invalid_request"
	CodeQuota           = "quota"
	CodeRateLimit       = "rate_limit"
	CodeAuth            = "auth"
	CodePermission      = "permission"
	CodeNotFound        = "not_found"
	CodeContentPolicy   = "content_policy"
	CodeRequestTooLarge = "request_too_large"
	CodeTimeout         = "timeout"
	CodeOverloaded      = "overloaded"
	CodeServer          = "server"
)

// Error is a safe error. Kind values include configuration, invalid_options, invalid_request, invalid_schema,
// unsupported, http, timeout, cancelled, transport, read, invalid_response, invalid_json and response_too_large.
// Code is one of the Code constants when Kind is http, or empty if the error could not be classified.
type Error struct {
	Kind, Code, Provider, FinishReason, RequestID string
	StatusCode                                    int
	RetryAfter                                    time.Duration
	Retryable                                     bool
	cause                                         error
}

func (e *Error) Error() string {
	if e.Code != "" {
		return fmt.Sprintf("ai %s: %s (status %d, %s)", e.Provider, e.Kind, e.StatusCode, e.Code)
	}
	return fmt.Sprintf("ai %s: %s (status %d)", e.Provider, e.Kind, e.StatusCode)
}
func (e *Error) Unwrap() error { return e.cause }

// NewError constructs a safe error without exposing upstream bodies or transport details.
func NewError(provider, kind string, cause error) *Error {
	return &Error{Provider: provider, Kind: kind, cause: cause}
}
