# DeepCW skimmer

Rust + Tauri desktop skimmer for the DeepCW streaming students (see the main README, section
「スキマー アプリ」). `core` holds the engine, `cli` the `deepcw-skim` command, `gui` the window.

```bash
cargo test --release -p deepcw-skimmer-core
cargo run --release -p deepcw-skim -- file.wav
cargo run --release -p deepcw-skim -- --demo 10
cd gui && npm install && npx tauri build
```
