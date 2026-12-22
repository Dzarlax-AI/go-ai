package ai

import (
	"context"
	"encoding/json"
)

// Decider is implemented by providers whose models answer closed questions with probabilities instead of text.
type Decider interface {
	Decide(ctx context.Context, r DecisionRequest) (DecisionResponse, error)
}

// DecisionRequest asks one or more independent questions about the same input.
type DecisionRequest struct {
	Model string
	// Input is the text to judge. Data is a JSON object or array to judge instead. At most one of them may be set.
	Input string
	Data  json.RawMessage
	// Images and Files are judged together with Input or Data, or alone. See Image and File for the limits.
	Images    []Image
	Files     []File
	Questions []Question
}

// QuestionType is the kind of answer a Question asks for.
type QuestionType string

const (
	// QuestionYesNo asks for the probability that the answer is yes.
	QuestionYesNo QuestionType = "yes_no"
	// QuestionChoice asks for one of Options.
	QuestionChoice QuestionType = "choice"
	// QuestionScore asks for a position on the scale that Options describe from low to high.
	QuestionScore QuestionType = "score"
)

// Question is one closed question.
type Question struct {
	// Name identifies the answer: 1 to 64 characters from [A-Za-z0-9_-], unique within the request.
	Name string
	// Instructions is the question itself. It is required.
	Instructions string
	Type         QuestionType
	// Options are the 2 to 255 choices, or the 2 to 10 levels of a score. They must be empty for a yes/no question.
	Options []Option
}

// Option is one choice, or one level of a score. Value is unique within the question; the value of a choice has up to
// 128 characters and no surrounding spaces or control characters. Description is optional.
type Option struct{ Value, Description string }

// DecisionResponse holds one Decision for every question, in the order of the questions.
type DecisionResponse struct {
	Provider, Model, RequestID string
	Decisions                  []Decision
	Usage                      Usage
}

// Decision is the answer to one question. Only the fields of its Type are set.
type Decision struct {
	Name string
	Type QuestionType
	// Refused means that the provider did not answer. It is not a "no": all other fields are empty.
	Refused bool
	// Probability is the probability of yes, for a yes/no question.
	Probability float64
	// Choice is the Value of the option the provider picked, for a choice.
	Choice string
	// Score is the probability-weighted level, where the first option is 0. It can lie between two levels.
	Score float64
	// Confidence is the provider's own measure, or nil. Providers and models define it differently, so do not compare
	// it between them.
	Confidence *float64
	// Probabilities of the options, in their order, for a choice or score; empty if the provider reports none.
	Probabilities []OptionProbability
}

// OptionProbability is the probability of the option with this Value.
type OptionProbability struct {
	Value       string
	Probability float64
}
