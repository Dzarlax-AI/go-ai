package ai

// ProviderToolType names a tool that the provider runs itself.
type ProviderToolType string

const (
	ProviderWebSearch     ProviderToolType = "web_search"
	ProviderWebFetch      ProviderToolType = "web_fetch"
	ProviderCodeExecution ProviderToolType = "code_execution"
	// ProviderXSearch searches posts on X; only Grok has it.
	ProviderXSearch ProviderToolType = "x_search"
	// ProviderMCP lets the provider call a remote MCP server.
	ProviderMCP ProviderToolType = "mcp"
)

// ProviderTool lets the model use a tool that the provider runs without asking the caller. Such tools cost extra and
// can send parts of the conversation to third parties. Each type may appear once, except ProviderMCP.
type ProviderTool struct {
	Type ProviderToolType
	// AllowedDomains or BlockedDomains, but not both, limit ProviderWebSearch and ProviderWebFetch. An entry is a host
	// name such as "example.com". An empty AllowedDomains must be nil.
	AllowedDomains, BlockedDomains []string
	// MCP is required for ProviderMCP and not allowed otherwise.
	MCP *MCPServer
}

// MCPServer is a remote MCP server that the provider connects to.
type MCPServer struct {
	// Name labels the server: letters, digits, "_" and "-", unique in the request.
	Name string
	// URL must use https.
	URL string
	// AuthToken is sent to the provider, which passes it to the server. Optional.
	AuthToken string
	// AllowedTools lists the tools that may be called without approval. Required.
	AllowedTools []string
}

// Citation links a part of Response.Text to a source that a provider tool found.
type Citation struct {
	URL, Title string
	// CitedText is the passage of the source, if the provider reports it.
	CitedText string
	// Start and End are the byte range in Response.Text that the source supports. Both are 0 if it is unknown. Grok puts
	// links such as [[1]](https://example.com) into the text, and the range is that of the link.
	Start, End int
}
