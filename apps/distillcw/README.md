# DistillCW (skimmer app)

DistillCW is this repo's skimmer app. The name keeps it apart from DeepCW itself: it runs a small
streaming student distilled from DeepCW, not the original model.

Rust + Tauri desktop skimmer for the DeepCW streaming students. User guide:
[docs/en/app.md](../../docs/en/app.md) ([日本語](../../docs/ja/app.md)). `core` holds the engine, `cli` the `distillcw-cli` command, `gui` the window.

```bash
cargo test --release -p distillcw-core
cargo run --release -p distillcw-cli -- file.wav
cargo run --release -p distillcw-cli -- --demo 10
cd gui && npm install && npx tauri build
```
