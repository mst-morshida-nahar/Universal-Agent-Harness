# Plugin Creator

Design secure, maintainable tools and connectors.

1. Define external system, user value, supported operations and non-goals.
2. Design typed input/output schemas and stable errors.
3. Apply least-privilege scopes; separate read-only from mutating actions.
4. Validate inputs, sanitize outputs, redact credentials and add audit metadata.
5. Test success, permission denial, malformed input, rate limits and upstream failure.
6. Document consent, credentials, retries and operational limits.

Never request secrets in chat or commit them. Mutating actions require explicit authorization and impact-appropriate approval.
