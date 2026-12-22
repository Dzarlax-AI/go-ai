package transport

import (
	"context"
	"encoding/json"
	"math"
	"strings"
	"time"
	"unicode/utf8"

	ai "github.com/Dzarlax-AI/go-ai"
)

// MaxModelsResponse is the response cap for model lists, which can be long and carry much that is ignored.
const MaxModelsResponse = 16 << 20

const maxPageToken = 4096

// ValidateList rejects malformed list requests before any network activity. paged says that the provider has pages.
func ValidateList(cfg ai.Config, r ai.ModelsRequest, provider string, paged bool) error {
	if err := validateAccess(cfg, provider); err != nil {
		return err
	}
	if r.PageToken == "" {
		return nil
	}
	if !paged {
		return Unsupported(provider)
	}
	if len(r.PageToken) > maxPageToken || !utf8.ValidString(r.PageToken) {
		return ai.NewError(provider, "invalid_request", nil)
	}
	return nil
}

// List fetches one page into v, a pointer to a struct.
func List(ctx context.Context, cfg ai.Config, provider, endpoint string, headers map[string]string, v any, idHeaders ...string) (string, error) {
	b, id, err := get(ctx, cfg, provider, endpoint, headers, MaxModelsResponse, idHeaders...)
	if err != nil {
		return id, err
	}
	if json.Unmarshal(b, v) != nil {
		return id, badList(provider, id)
	}
	return id, nil
}

// FinishList checks and completes out. listed says whether the response had a list at all, more whether the provider
// announced another page, and next is its token.
func FinishList(out ai.ModelsResponse, r ai.ModelsRequest, listed, more bool, next string) (ai.ModelsResponse, error) {
	bad := !listed
	for _, m := range out.Models {
		bad = bad || strings.TrimSpace(m.ID) == ""
	}
	if more {
		// A token that repeats or that ValidateList rejects would trap or break a caller's loop.
		bad = bad || next == "" || next == r.PageToken || len(next) > maxPageToken
		out.NextPageToken = next
	}
	if bad {
		return ai.ModelsResponse{Provider: out.Provider, RequestID: out.RequestID}, badList(out.Provider, out.RequestID)
	}
	return out, nil
}

func badList(provider, id string) *ai.Error {
	e := ai.NewError(provider, "invalid_response", nil)
	e.RequestID = id
	return e
}

// Limit is a token limit. A value that is not a positive whole number reads as nil in Tokens instead of failing.
type Limit struct{ Tokens *int }

func (l *Limit) UnmarshalJSON(b []byte) error {
	l.Tokens = nil // a repeated key decodes into the same value
	var f float64
	if json.Unmarshal(b, &f) == nil && f >= 1 && f <= math.MaxInt32 && f == math.Trunc(f) {
		n := int(f)
		l.Tokens = &n
	}
	return nil
}

// Date reads Unix seconds, an RFC 3339 time or a YYYY-MM-DD date, in UTC. Anything else, and the epoch, which stands for
// an unknown date, reads as the zero time instead of failing.
type Date struct{ Time time.Time }

func (d *Date) UnmarshalJSON(b []byte) error {
	d.Time = time.Time{}
	var seconds int64
	var text string
	var t time.Time
	if json.Unmarshal(b, &seconds) == nil {
		t = time.Unix(seconds, 0)
	} else if json.Unmarshal(b, &text) == nil {
		var err error
		if t, err = time.Parse(time.RFC3339, text); err != nil {
			t, _ = time.Parse(time.DateOnly, text)
		}
	}
	if t.Unix() > 0 {
		d.Time = t.UTC()
	}
	return nil
}

// Text is an optional text. Anything else reads as empty instead of failing.
type Text string

func (t *Text) UnmarshalJSON(b []byte) error {
	*t = ""
	var s string
	if json.Unmarshal(b, &s) == nil {
		*t = Text(s)
	}
	return nil
}

// Texts is an optional list of texts without its empty or unreadable items.
type Texts []string

func (t *Texts) UnmarshalJSON(b []byte) error {
	*t = nil
	var items []Text
	if json.Unmarshal(b, &items) == nil {
		for _, s := range items {
			if s != "" {
				*t = append(*t, string(s))
			}
		}
	}
	return nil
}
