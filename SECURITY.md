# Security Policy

## Secrets

- Never commit API keys, access tokens, passwords, private keys, or populated `.env` files.
- Provider adapters must obtain credentials from environment variables or a dedicated secret manager.
- Do not include credentials in prompts, tool outputs, exceptions, logs, test fixtures, or issue reports.
- Use `.env.example` only for variable names and safe placeholder descriptions; never put working credentials in it.

## Tool execution

- The runtime executes only tools explicitly registered by the application.
- Do not register shell, filesystem, network, or deployment tools in an untrusted environment without a separate sandbox, authorization policy, resource limits, and audit trail.
- Model-generated tool arguments are untrusted input and must be validated by each tool adapter.

## Reporting

Report suspected vulnerabilities privately to the repository maintainer rather than opening a public issue with exploit details.
