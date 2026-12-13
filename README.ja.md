# deepcw-distill

[English](README.md) ・ この文書は英語版（原本）の翻訳です（2026-12-13 の版）。

[DeepCW](https://github.com/e04/deepcw-engine) から蒸留した小さなストリーミング CW（モールス）デコーダーと、それを使ったデスクトップの CW スキマー **DistillCW** です。

- **モデル**（st96la_c）：約 92 万パラメータで、DeepCW の約 4 分の 1 の大きさです。音声を 0.48 秒ずつ受け取りながらデコードし、遅れは最大で約 1 秒、CPU は 1 コアで音声 1 秒あたり約 1.6 ms です。強い信号は誤りなく読み、弱い信号（−15 dB 付近）やパイルアップでは DeepCW より誤りが少なくなっています。
- **アプリ** DistillCW：受信機の帯域にある CW をすべて同時にデコードする（スキマー）か、1 局を追ってデコードします（シングル）。Windows・macOS・Linux で動き、パイルアップではピッカーがどの局を取るかを勧めます。

| 10 分の DX パイルアップのシミュレーション（1 時間あたりの交信数） | パイルアップ、同時に 10 局 | シングル、少数の局 |
|---|---|---|
| 理想デコーダー（すべてのコールを完全に読む） | 278 | 139 |
| 現実的な上限（10 Hz・3 dB 以内で重なったコールは読めない） | 269 | 134 |
| **DistillCW** | **175** | **120** |
| 同じアプリで DeepCW 自身のデコーダーを使った場合 | 55 | 38 |

どの測定でも、誤ったコールで交信を記録したことはありません。測り方は [docs/ja/results.md](docs/ja/results.md)（準備中。今は [docs/ja/notes.md](docs/ja/notes.md) の記録を参照）にあります。

## どこから読むか

| したいこと | 読む文書 |
|---|---|
| アプリで受信機の CW をデコードする | [docs/ja/app.md](docs/ja/app.md) |
| 自分のプログラムでモデルを使う | [docs/ja/model.md](docs/ja/model.md)（準備中） |
| モデルをさらに学習させる、新しく学習する | [docs/ja/training.md](docs/ja/training.md)（準備中） |

## ダウンロード

[DistillCW のリリース](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.1.0)にあるもの：

| ファイル | 中身 |
|---|---|
| `DistillCW.exe` | Windows 用のアプリ。インストールせずに動きます |
| `DistillCW_<版>_x64-setup.exe` | Windows 用のアプリのインストーラー |
| `DistillCW_<版>_aarch64.dmg` | macOS（Apple Silicon）用のアプリ |
| `st96la_c_stream.onnx` ＋ `.json` | モデルのストリーミング版（アプリが使うもの） |
| `st96la_c.onnx` ＋ `.json` | モデルの全区間版。入出力は DeepCW の `model.onnx` と同じです |

ストリーミング版のモデルは、このリポジトリの `apps/distillcw/models/model_stream.onnx` にもあります。

## リポジトリの構成

```
apps/distillcw/   アプリ DistillCW（Rust + Tauri）：エンジン、distillcw-cli、画面
deepcw_distill/   学習のコード（PyTorch）：モデル、データ、蒸留、書き出し
scripts/          検証、ストリーミングの参照デコーダー、デモの測定
docs/en, docs/ja  ドキュメント（英語が原本、日本語は翻訳）
```

## ライセンス

MIT（[LICENSE](LICENSE)）です。コードと学習済みモデルの両方に適用します。教師の DeepCW（[e04/deepcw-engine](https://github.com/e04/deepcw-engine)）も MIT です。DeepCW はこのリポジトリには含めず、学習のときに `scripts/setup.sh` で取得します。
