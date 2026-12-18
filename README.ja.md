# deepcw-distill

[English](README.md) ・ この文書は英語版（原本）の翻訳です（2026-12-17 の版）。

[DeepCW](https://github.com/e04/deepcw-engine) から蒸留した小さなストリーミング CW（モールス）デコーダーと、それを使った DX パイルアップ向けのデスクトップの CW スキマー **DistillCW** です。

- **モデル**（st96la_c）は、音声を 0.48 秒ずつ受け取りながらデコードします。大きさは DeepCW の 4 分の 1 です。強い信号は誤りなく読み、弱い信号とパイルアップでは DeepCW より誤りが少なくなっています。
- **アプリ** DistillCW は、受信機の帯域にある CW をすべて同時にデコードする（Skimmer）か、1 局を追ってデコードし（Single）、パイルアップではピッカーがどの局を取るかを勧めます。Windows 版と macOS 版はダウンロードしてすぐに使えます。Linux ではソースからビルドしてください。インストール不要の [Web 版](https://jl1nie.github.io/deepcw-distill/)もあり、ブラウザで動きます。

## 成績

10 分間の DX パイルアップのシミュレーションを、デコーダーがコピーした文字だけで自動運用したときの、1 時間あたりの交信数です（30 回の平均、Single は 60 回）。

| デコーダー | Pileup、同時に 10 局 | Single、少数の局 |
|---|---|---|
| 理想（すべてのコールを完全に読む） | 278 | 139 |
| 現実的な上限（10 Hz・3 dB 以内で重なったコールは、耳と同じく区別できない） | 269 | 134 |
| **DistillCW** | **175**（上限の 65%） | **120**（89%） |
| 同じアプリで DeepCW 自身のデコーダーを使った場合 | 55 | 38 |

誤ったコールで記録した交信はありません。モデル単体で DeepCW と比べると次のとおりです。

| | st96la_c | DeepCW |
|---|---|---|
| パラメータ数 | 92 万 | 360 万 |
| 遅れ | 最大約 1 秒 | 12 秒の窓。文字の確定は 2〜3 秒後 |
| CPU（音声 1 秒あたり） | 約 1.6 ms（1 スレッド） | — |
| 強い信号の誤り（+20 dB、300 クリップ） | 0 | 0 |
| −15 / −16 dB での文字誤り率 | 14.1% / 27.9% | 18.5% / 45.8% |
| 10 局のパイルアップで目的局のコールを正しく読めた割合 | 83.3% | 66.2% |

測り方と、ここまでに試したことは [docs/ja/results.md](docs/ja/results.md)（今の成績。それより前の記録は [docs/ja/notes.md](docs/ja/notes.md)）にあります。

## どこから読むか

| したいこと | 読む文書 |
|---|---|
| 受信機の CW をデコードする | [アプリのガイド](docs/ja/app.md)：インストール、無線機との接続、Skimmer と Single、ピッカー、デモ |
| PC なしで M5Stack CoreS3 で CW をデコードする | [CoreS3 のガイド](docs/ja/cores3.md)：ファームウェアの書き込み、Wi-Fi と IC-705 の設定、使い方 |
| 自分のプログラムで CW をデコードする | [モデルの使い方](docs/ja/model.md)：入出力の約束、スペクトログラム、ストリーミングの状態、必須の初期化、Python と Rust の例 |
| モデルをさらに学習させる | [学習](docs/ja/training.md)：準備、レシピ（st96la_c、H0b と S1b、試して採らなかったもの）、フラグ、モデルの評価のしかた |

### すぐに試すには

**アプリ**：[リリース](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.2.0)から `DistillCW.exe`（Windows）か `.dmg`（macOS、Apple Silicon）をダウンロードし、サウンドカードを選んで ▶ Start を押します。最初に Demo を選ぶと、仮想のパイルアップをさばく様子を見られます。[Web 版](https://jl1nie.github.io/deepcw-distill/)なら、同じエンジンとモデルがブラウザで動きます。

**モデル**（Python。numpy と onnxruntime だけで動きます）：

```bash
python scripts/stream_decode.py apps/distillcw/models/model_stream.onnx --wav recording.wav
```

**コマンドライン**（Rust。録音の中の局をすべてデコードします）：

```bash
cd apps/distillcw && cargo run --release -p distillcw-cli -- recording.wav
```

**学習**（PyTorch が動く GPU。これはゼロから 15 万ステップ学習します）：

```bash
pip install -r requirements.txt && bash scripts/setup.sh && python scripts/verify_teacher.py
python -m deepcw_distill.train --preset st96la --prosign-tokens --alpha 0.5 --kd-delay 4 --out runs/mine
```

## ダウンロード

[DistillCW 0.2.0 のリリース](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.2.0)にあるもの：

| ファイル | 中身 |
|---|---|
| `DistillCW.exe` | Windows 用のアプリ。インストールせずに動きます |
| `DistillCW_<版>_x64-setup.exe` | Windows 用のアプリのインストーラー |
| `DistillCW_<版>_aarch64.dmg` | macOS（Apple Silicon）用のアプリ（公証していないので、アプリのガイドを参照） |

モデルのファイルは [0.1.0 のリリース](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.1.0)にあります：

| ファイル | 中身 |
|---|---|
| `st96la_c_stream.onnx` ＋ `.json` | モデルのストリーミング版（DistillCW 0.1.0 が使うもの） |
| `st96la_c.onnx` ＋ `.json` | モデルの全区間版。入出力は DeepCW の `model.onnx` と同じです |

0.2.0 のストリーミング版のモデル（H0）は、このリポジトリの `apps/distillcw/models/model_stream.onnx` にあります。

## リポジトリの構成

```
apps/distillcw/   アプリ DistillCW（Rust + Tauri）：エンジン、distillcw-cli、画面
deepcw_distill/   学習のコード（PyTorch）：モデル、データ、蒸留、書き出し
scripts/          検証、ストリーミングの参照デコーダー、デモの測定
docs/en, docs/ja  ドキュメント（英語が原本、日本語は翻訳）
```

## 現状

- DistillCW 0.2.0、モデルは H0（2026-12-18）。デモで同じシードの 0.1.0 と比べると、1 時間あたりの交信数はパイルアップで 20.6、シングルモードで 19.8 多くなりました。パイルアップではおよそ半分がピッカー、半分がモデルによるものです（[results.md](docs/ja/results.md)）。DistillCW 0.1.0（モデル st96la_c、2026-12-12）はそのリリースページに残しています。
- 0.2.0 からアプリは H0（過去 2 チャンクの `st120la` を、複数の送信を含む長いクリップで学習したもの。[model_family_plan.md](docs/ja/model_family_plan.md) の手順 4）を埋め込んでいます。無音のあとの初期化なしで連続した音声を読めます。模擬交信のコーパスでの文字誤り率は、置き換えた `st120la`（過去 10 チャンク、初期化あり）の 29.9% に対して 17.8% です。数秒前に別の送信があったときに送信の頭が落ちることもなくなり、チューニングのキャリアを `0` と読むこともほとんどなくなりました。2026-12-17 からは flutter を含むフェージングでも学習していて、弱いフェージングの信号をよく読みます（[results.md](docs/ja/results.md)）。デモでは 1 時間あたり 181 交信（前のモデルは 178。10 シードで、差は誤差の範囲）で、BUST はありません。st96la_c は `apps/distillcw/models/st96la_c_stream.onnx` としてリポジトリに残しています。上の表はまだ st96la_c の値です。
- 今のモデル（アプリの H0b、CoreS3 の S1b）を作った手順と、各段階を決めた測定、試して採らなかったもの：[training.md の 4.2 節と 4.3 節](docs/ja/training.md#42-h0b-と-s1b今のモデルの作り方)。
- プレビュー：M5Stack CoreS3（ESP32-S3）単体で、IC-705 で受信している局を Wi-Fi 経由で解読するデコーダー（[インストールと使い方](docs/ja/cores3.md)、設計は [docs/ja/esp32.md](docs/ja/esp32.md)）。

## ライセンスと謝辞

MIT（[LICENSE](LICENSE)）で、コードと学習済みモデルの両方に適用します。モデルは e04 さんの DeepCW（[e04/deepcw-engine](https://github.com/e04/deepcw-engine)、MIT）から蒸留しました。DeepCW はこのリポジトリには含めず、学習のときに `scripts/setup.sh` で取得します。モデルを使うときは、両方を明記してください。
