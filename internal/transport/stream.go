package transport

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"mime"

	ai "github.com/Dzarlax-AI/go-ai"
)

const (
	// maxEvent bounds one event, unless the response limit is higher; a terminal event can carry the whole response.
	maxEvent = 4 << 20
	// maxStream bounds the raw stream, whose events are far larger than the text they carry.
	maxStream = 64 << 20
)

// Assembler rebuilds a provider's ordinary response body from its stream events, so that streaming and
// non-streaming answers are parsed by the same code.
type Assembler interface {
	// Event handles the data of one event. done means that the terminal event has arrived.
	Event(data []byte) (done bool, err error)
	// Body returns the response body. ok is false if the stream ended too early for one.
	Body() (body []byte, ok bool)
}

// callbackError marks an error of the caller's callback, which must reach the caller unchanged.
type callbackError struct{ err error }

func (e callbackError) Error() string { return e.err.Error() }

// Emitter reports progress to the caller.
type Emitter func(ai.Event) error

// Text reports a piece of answer text.
func (on Emitter) Text(s string) error {
	if s == "" {
		return nil
	}
	return on.send(ai.Event{Type: ai.EventText, Text: s})
}

// Call reports a complete tool call.
func (on Emitter) Call(c ai.ToolCall) error {
	c.Arguments = append(json.RawMessage(nil), c.Arguments...)
	return on.send(ai.Event{Type: ai.EventToolCall, ToolCall: &c})
}

func (on Emitter) send(e ai.Event) error {
	if on == nil {
		return nil
	}
	if err := on(e); err != nil {
		return callbackError{err}
	}
	return nil
}

// Stream performs one POST attempt whose answer is a server-sent event stream, and returns the assembled response body,
// of at most limit bytes.
func Stream(ctx context.Context, cfg ai.Config, provider, endpoint string, headers map[string]string, body any, limit int64, a Assembler, idHeaders ...string) ([]byte, string, error) {
	h := map[string]string{"Accept": "text/event-stream"}
	for k, v := range headers {
		h[k] = v
	}
	resp, id, err := open(ctx, cfg, provider, endpoint, h, body, idHeaders)
	if err != nil {
		return nil, id, err
	}
	defer resp.Body.Close()
	// A failure can arrive as an ordinary JSON body instead of a stream; the caller parses it like any other answer.
	if kind, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type")); kind == "application/json" {
		return readBody(ctx, provider, id, resp.Body, limit)
	}
	b, err := readStream(ctx, provider, resp.Body, limit, a)
	if err != nil {
		var cb callbackError
		if errors.As(err, &cb) {
			return nil, id, cb.err
		}
		var e *ai.Error
		if errors.As(err, &e) && id != "" {
			e.RequestID = id
		}
		return nil, id, err
	}
	return b, id, nil
}

func interrupted(provider string) *ai.Error {
	e := ai.NewError(provider, "stream_interrupted", nil)
	e.Retryable = true
	return e
}

// scanLines splits at LF, CRLF and CR, all of which end a line of an event stream. A line that ends with CR is
// returned at once, because the server may send nothing more before the next event.
func scanLines() bufio.SplitFunc {
	afterCR := false
	return func(data []byte, atEOF bool) (int, []byte, error) {
		skip := 0
		if afterCR && len(data) > 0 {
			afterCR = false
			if data[0] == '\n' {
				skip = 1
			}
		}
		rest := data[skip:]
		if i := bytes.IndexAny(rest, "\r\n"); i >= 0 {
			afterCR = rest[i] == '\r'
			return skip + i + 1, rest[:i], nil
		}
		if atEOF && len(rest) > 0 {
			return len(data), rest, nil
		}
		return skip, nil, nil
	}
}

func readStream(ctx context.Context, provider string, r io.Reader, limit int64, a Assembler) ([]byte, error) {
	limited := &io.LimitedReader{R: r, N: maxStream + 1}
	lines := bufio.NewScanner(limited)
	// An event can hold the whole response, plus its envelope.
	eventLimit := int(max(maxEvent, limit)) + 64<<10
	lines.Buffer(make([]byte, 0, 64<<10), eventLimit)
	lines.Split(scanLines())
	finish := func() ([]byte, error) {
		b, ok := a.Body()
		if !ok {
			return nil, interrupted(provider)
		}
		if int64(len(b)) > limit {
			return nil, ai.NewError(provider, "response_too_large", nil)
		}
		return b, nil
	}
	var data []byte
	first, pending := true, false
	for lines.Scan() {
		line := lines.Bytes()
		if first {
			line = bytes.TrimPrefix(line, []byte("\xef\xbb\xbf"))
			first = false
		}
		if len(line) == 0 {
			if !pending {
				continue
			}
			done, err := a.Event(data)
			if err != nil {
				return nil, err
			}
			if done {
				return finish()
			}
			data, pending = data[:0], false
			continue
		}
		// Other fields repeat what the data says; lines that start with a colon are keep-alive comments.
		value, ok := bytes.CutPrefix(line, []byte("data:"))
		if !ok {
			continue
		}
		if pending {
			data = append(data, '\n')
		}
		data = append(data, bytes.TrimPrefix(value, []byte(" "))...)
		pending = true
		if len(data) > eventLimit {
			return nil, ai.NewError(provider, "response_too_large", nil)
		}
	}
	if err := lines.Err(); err != nil {
		switch {
		case errors.Is(err, bufio.ErrTooLong):
			return nil, ai.NewError(provider, "response_too_large", nil)
		case ctx.Err() != nil:
			return nil, contextError(provider, ctx.Err())
		case errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded):
			return nil, contextError(provider, err)
		}
		return nil, interrupted(provider)
	}
	if limited.N <= 0 {
		return nil, ai.NewError(provider, "response_too_large", nil)
	}
	// The last event may lack its blank line. A cut-off event is an interruption, not a malformed one.
	if pending {
		if !json.Valid(data) && string(data) != "[DONE]" {
			return nil, interrupted(provider)
		}
		if _, err := a.Event(data); err != nil {
			return nil, err
		}
	}
	return finish()
}
