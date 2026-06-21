# Project AGENTS.md

## Error Handling And Fallbacks

- Do not add fallback behavior unless the user explicitly asks for it.
- If a dependency, model, API feature, data file, or external service is missing, raise a clear error instead of silently substituting alternate behavior.
- Error messages must include enough context to debug the issue, such as file paths, request URLs, status codes, response bodies, and relevant parameters.
- Fix root causes directly. Do not hide failures behind default values, heuristic substitutes, or degraded behavior.

