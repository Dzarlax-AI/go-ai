package transport

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	ai "github.com/Dzarlax-AI/go-ai"
	"io"
	"math"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// MaxRequest bounds the serialized request, with attachments in base64.
const MaxRequest = 32 << 20
const MaxResponse = 2 << 20

// defaultTimeout applies when the caller supplies no HTTP client. Reasoning models can take minutes to answer.
const defaultTimeout = 10 * time.Minute

var modelID = regexp.MustCompile(`^[A-Za-z0-9._-]{1,128}$`)

// routedModelID also accepts router-style IDs such as "vendor/model", "vendor/model:variant" and the alias
// "~vendor/model-latest".
var routedModelID = regexp.MustCompile(`^(?:~?[A-Za-z0-9._-]{1,64}/)?[A-Za-z0-9._-][A-Za-z0-9._:-]{0,127}$`)

// tunedModelID also accepts fine-tuned model IDs such as "ft:gpt-4.1-mini:org::id".
var tunedModelID = regexp.MustCompile(`^[A-Za-z0-9._-][A-Za-z0-9._:-]{0,255}$`)

// Validate rejects malformed inputs before any network activity.
func Validate(cfg ai.Config, r ai.Request, provider string) error {
	return validate(cfg, r, provider, modelID)
}

// ValidateRouted is Validate for routers whose model IDs carry a vendor prefix. The model is only sent in the body.
func ValidateRouted(cfg ai.Config, r ai.Request, provider string) error {
	return validate(cfg, r, provider, routedModelID)
}

// ValidateTuned is Validate for providers whose fine-tuned model IDs contain colons. The model is only sent in the body.
func ValidateTuned(cfg ai.Config, r ai.Request, provider string) error {
	return validate(cfg, r, provider, tunedModelID)
}

func validate(cfg ai.Config, r ai.Request, provider string, model *regexp.Regexp) error {
	if err := validateConfig(cfg, r.Model, provider, model); err != nil {
		return err
	}
	if r.Temperature != nil && (math.IsNaN(*r.Temperature) || math.IsInf(*r.Temperature, 0) || *r.Temperature < 0 || *r.Temperature > 2) {
		return ai.NewError(provider, "invalid_options", nil)
	}
	if r.MaxOutputTokens != nil && *r.MaxOutputTokens <= 0 {
		return ai.NewError(provider, "invalid_options", nil)
	}
	return validateConversation(r, provider)
}

func validateConfig(cfg ai.Config, id, provider string, model *regexp.Regexp) error {
	if !model.MatchString(id) {
		return ai.NewError(provider, "configuration", nil)
	}
	return validateAccess(cfg, provider)
}

// validateAccess checks the key and the endpoint.
func validateAccess(cfg ai.Config, provider string) error {
	if strings.TrimSpace(cfg.APIKey) == "" {
		return ai.NewError(provider, "configuration", nil)
	}
	if cfg.BaseURL != "" {
		u, err := url.Parse(cfg.BaseURL)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || u.Opaque != "" {
			return ai.NewError(provider, "configuration", nil)
		}
	}
	return nil
}

func contextError(provider string, err error) *ai.Error {
	kind := "transport"
	retry := true
	var cause error
	if errors.Is(err, context.Canceled) {
		kind = "cancelled"
		retry = false
		cause = context.Canceled
	} else if errors.Is(err, context.DeadlineExceeded) {
		kind = "timeout"
		cause = context.DeadlineExceeded
	}
	e := ai.NewError(provider, kind, cause)
	e.Retryable = retry
	return e
}

// StatusError is the safe error for a provider-reported HTTP status, including errors reported inside a 200 body.
// body is the JSON that describes the error; it only selects Code and is not kept.
func StatusError(provider string, status int, id string, body []byte) *ai.Error {
	e := ai.NewError(provider, "http", nil)
	e.StatusCode = status
	e.RequestID = id
	e.Code = classify(provider, status, body)
	e.Retryable = status == 408 || status == 429 || status >= 500
	return e
}

// SafeID returns s if it is a short printable ASCII identifier, otherwise "".
func SafeID(s string) string {
	if len(s) > 256 {
		return ""
	}
	for _, c := range s {
		if c < 0x21 || c > 0x7e {
			return ""
		}
	}
	return s
}
func retryAfter(v string) time.Duration {
	v = strings.TrimSpace(v)
	if v == "" {
		return 0
	}
	digits := true
	for _, r := range v {
		if r < '0' || r > '9' {
			digits = false
			break
		}
	}
	if digits {
		n, err := strconv.ParseUint(v, 10, 64)
		if err != nil || n > uint64(math.MaxInt64/int64(time.Second)) {
			return time.Duration(math.MaxInt64)
		}
		return time.Duration(n) * time.Second
	}
	if t, err := http.ParseTime(v); err == nil {
		d := time.Until(t)
		if d > 0 {
			return d
		}
	}
	return 0
}

// open sends one POST attempt with body as JSON; see send.
func open(ctx context.Context, cfg ai.Config, provider, endpoint string, headers map[string]string, body any, idHeaders []string) (*http.Response, string, error) {
	b, err := json.Marshal(body)
	if err != nil || len(b) > MaxRequest {
		return nil, "", ai.NewError(provider, "request_too_large_or_invalid", nil)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(b))
	if err != nil {
		return nil, "", ai.NewError(provider, "configuration", nil)
	}
	req.Header.Set("Content-Type", "application/json")
	return send(ctx, cfg, provider, req, headers, idHeaders)
}

// get performs one GET attempt and returns the whole response body, of at most limit bytes, and the request ID; see send.
func get(ctx context.Context, cfg ai.Config, provider, endpoint string, headers map[string]string, limit int64, idHeaders ...string) ([]byte, string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, "", ai.NewError(provider, "configuration", nil)
	}
	resp, id, err := send(ctx, cfg, provider, req, headers, idHeaders)
	if err != nil {
		return nil, id, err
	}
	defer resp.Body.Close()
	return readBody(ctx, provider, id, resp.Body, limit)
}

// send makes one attempt and returns a 200 response, whose body the caller closes. headers are set on the request; the
// first idHeaders response header present is the request ID.
func send(ctx context.Context, cfg ai.Config, provider string, req *http.Request, headers map[string]string, idHeaders []string) (*http.Response, string, error) {
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: defaultTimeout}
	}
	copyClient := *client
	copyClient.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	resp, err := copyClient.Do(req)
	if err != nil {
		return nil, "", contextError(provider, err)
	}
	id := ""
	for _, h := range idHeaders {
		if id = SafeID(resp.Header.Get(h)); id != "" {
			break
		}
	}
	if resp.StatusCode != http.StatusOK {
		defer resp.Body.Close()
		// The body only refines the error code, so a failed read is not an error of its own.
		detail, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
		e := StatusError(provider, resp.StatusCode, id, detail)
		e.RetryAfter = retryAfter(resp.Header.Get("Retry-After"))
		return nil, id, e
	}
	return resp, id, nil
}

// Do performs one POST attempt and returns the whole response body, of at most limit bytes, and the request ID; see open.
func Do(ctx context.Context, cfg ai.Config, provider, endpoint string, headers map[string]string, body any, limit int64, idHeaders ...string) ([]byte, string, error) {
	resp, id, err := open(ctx, cfg, provider, endpoint, headers, body, idHeaders)
	if err != nil {
		return nil, id, err
	}
	defer resp.Body.Close()
	return readBody(ctx, provider, id, resp.Body, limit)
}

func readBody(ctx context.Context, provider, id string, r io.Reader, limit int64) ([]byte, string, error) {
	b, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		if ctx.Err() != nil {
			e := contextError(provider, ctx.Err())
			e.RequestID = id
			return nil, id, e
		}
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			e := contextError(provider, err)
			e.RequestID = id
			return nil, id, e
		}
		e := ai.NewError(provider, "read", nil)
		e.RequestID = id
		return nil, id, e
	}
	if int64(len(b)) > limit {
		e := ai.NewError(provider, "response_too_large", nil)
		e.RequestID = id
		return nil, id, e
	}
	return b, id, nil
}

// TypeStatus returns the HTTP status that an error type of OpenAI or Claude stands for, or 0 if it is unknown.
func TypeStatus(kind string) int {
	switch kind {
	case "invalid_request_error":
		return 400
	case "authentication_error":
		return 401
	case "billing_error":
		return 402
	case "permission_error":
		return 403
	case "not_found_error":
		return 404
	case "request_too_large":
		return 413
	case "rate_limit_error":
		return 429
	case "timeout_error":
		return 504
	case "overloaded_error":
		return 529
	}
	return 0
}
