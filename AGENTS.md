# Project guidance

## Commands

- `go test -race -count=1 ./...`
- `go vet ./...`
- `go mod verify`

## Architecture

Package `ai` defines provider-neutral contracts for generation, streaming, decisions, embeddings and model lists. Package `models` is a dated catalog of documented model capabilities that the providers never consult; every value needs a source. `providers/openai`, `providers/gemini`, `providers/anthropic`, `providers/xai`, `providers/deepseek` and `providers/openrouter` implement them; `providers/typesafe` implements only `Decider` and `ModelLister`; OpenAI, xAI and DeepSeek share `internal/responses`; decision APIs share `internal/decisions`; `internal/transport` handles validation, schema normalization and HTTP. Preserve one-attempt behavior, safe errors, usage semantics, and schema handling. Tests and examples use synthetic HTTP responses and must not call real providers.

## Language and plans

- Everything in this public repository is in English: code, comments, documentation, plans, commit messages and pull requests, whatever language the discussion uses.
- Keep plans here, not in other repositories: `docs/roadmap.md` for direction, `docs/ai-plans/YYYY-MM-DD-<topic>.md` for one plan each. Update the plan's status and results when the work is done.
- Do not name private projects, their paths or internal details; describe consumers generically.

## Environment variables

The library does not automatically read environment variables. Callers explicitly supply credentials through `ai.Config.APIKey`; do not put real credentials in tests, examples, or repository files.
