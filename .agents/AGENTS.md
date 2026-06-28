# Workspace Rules for Antigravity (Gemini)

This file contains coding standards, workspace guidelines, and rules for the AI coding agents working on the Market Sentiment Analysis project.

## Agent Behavior Guidelines

### 1. Verification First
- Always verify your changes before declaring them complete.
- Use the helper scripts under [scripts/](file:///c:/Users/risha/Desktop/Market_Sentiment_Analysis/scripts) to check linting (`scripts/lint.ps1`) and testing (`scripts/test.ps1`).
- If tests or linters do not exist or are failing, prioritize fixing them or implementing basic test cases.

### 2. Precise Edits
- Do not rewrite entire files if you are only modifying a few lines. Use precise code-editing tools (like `replace_file_content` or `multi_replace_file_content`) to target the exact blocks.
- Preserve existing comments, docstrings, and headers unless they are explicitly being replaced.

### 3. No Placeholders
- Avoid writing `TODO`, `// ... rest of code`, or placeholder implementations. Code must be fully implemented, functional, and syntactically correct.

---

## Coding Standards

### Python (Backend / Scripts)
- **Formatting**: Adhere to PEP 8 standards. Use `black` or `yapf` if configured.
- **Type Hints**: Use type hints for all function arguments and return types to ensure correctness (e.g., `def fetch_sentiment(ticker: str) -> float:`).
- **Docstrings**: Document all modules, classes, and public functions using Google or Sphinx style docstrings.
- **Error Handling**: Use explicit try-except blocks. Avoid catching generic exceptions (like `except:`) without logging or raising.

### Web/JavaScript/TypeScript (Frontend / Node)
- **Type Safety**: Prefer TypeScript over JavaScript. Keep strict type checking enabled.
- **Styling**: Use Prettier and ESLint configurations defined in the workspace.
- **Framework Conventions**: Follow the React or Next.js directory guidelines if applicable.

---

## Directory Organization & Conventions

- All main application source files belong in [src/](file:///c:/Users/risha/Desktop/Market_Sentiment_Analysis/src).
- All tests belong in [tests/](file:///c:/Users/risha/Desktop/Market_Sentiment_Analysis/tests), mirroring the directory structure of `src`.
- Platform-agnostic automation scripts belong in [scripts/](file:///c:/Users/risha/Desktop/Market_Sentiment_Analysis/scripts).
- Architectural and design documentation belongs in [docs/](file:///c:/Users/risha/Desktop/Market_Sentiment_Analysis/docs).

---

## Definition of Done (DoD)
A task is considered complete only when:
1. The code builds successfully with zero errors.
2. All unit and integration tests pass successfully.
3. Code changes have been documented in the appropriate docstrings or `README.md` updates.
4. A walkthrough has been generated to summarize the modifications.
