# lazybug Development Rules

- **Architecture**: 10-crate Rust workspace (`crates/*`) for harness, Mode/Plugin kernel (`lazybug-kernel`), 4-quadrant RPC Host & Axum HTTP/WS webserver (`lazybug-host`), tools, RAG memory, Headroom-lite compression, MCP, session DAG, and CLI, paired with a React + TypeScript + Vite Web UI (`web/`). Python (`python/lazybug/{providers,policy,extensions,bridge.py}`) stays strictly for providers (`vibe`, `deepseek`, `agy`), policy, web tools, and extensions. Sessions, modes (= profiles), and plugins/extensions share `~/.lazybug/` (or `$LAZYBUG_HOME`) across all installed apps/TUI on the same device.
- **Zero bloat**: No unnecessary crates, proxies, or heavy runtime dependencies. Keep diffs minimal and surgical.
- **Quality gate (required before PR)**:
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo clippy -p lazybug-cli --no-default-features -- -D warnings`
  - `cargo test --workspace`
  - `uv run --project python --with pytest --with pytest-asyncio --with httpx --with pydantic pytest python/tests`
  - `cd web && pnpm build`
- **Release builds**: Always compile official releases with `cargo build --release --no-default-features -p lazybug-cli` (after `cd web && pnpm build`).
- **Git**: `main` is PR-only. Branch off `main`, stage explicit paths, never force-push or commit personal skills/extensions/secrets.
