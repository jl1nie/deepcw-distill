# deepcw-distill

[English](README.md) ・ この文書は英語版（原本）の翻訳です（2026-12-23 の版）。

[DeepCW](https://github.com/e04/deepcw-engine) から蒸留した小さなストリーミング CW（モールス）デコーダーと、それを使ったプログラムです。モデル H0b は DeepCW の約 4 分の 1 の大きさで、音声を受け取りながらデコードします（文字の遅れは約 1 秒、仮の推論を使えば 0.2 秒）。強い信号はほとんど誤りなく読み、弱い信号とパイルアップでは DeepCW より誤りが少なくなっています。どのプログラムもこのモデルを int8 で、Rust だけで動かします。PC でも、Web ブラウザでも、マイコンでも動きます。

学習したモデルなのはデコーダーです。どの局を取るかを勧めるピッカーと、デモのオペレーターは、デコーダーがコピーした文字に人が書いたルールを当てはめるもので、何も学習しません。

## ここにあるもの

| | できること | ガイド |
|---|---|---|
| **アプリ DistillCW**（Windows、macOS。Linux はソースから。[Web 版](https://jl1nie.github.io/deepcw-distill/)もあり） | 受信機の帯域にある CW をすべて同時にデコードする（Skimmer）か、1 局を追ってデコードします（Single）。パイルアップではピッカーがどの局を取るかを勧めます。デモでは、DX パイルアップ、コンテストのラン、他局と競う S&P を、デコーダーがコピーした文字だけで運用します | [app.md](docs/ja/app.md) |
| **コンテスト用スキマー distillcw-skim**（コマンドライン） | SpyServer から 40 m の CW バンド全体をデコードし、CW Skimmer Server と同じように telnet でロギングソフトにスポットを送ります。試すための代わりのサーバーが、ALL JA コンテストの合成バンドを流します | [app.md の 11 節](docs/ja/app.md#11-コンテスト用スキマーコマンドライン) |
| **C API と Rust のクレート** | 受信機をまるごとライブラリにしたもの。ロガーなどリアルタイムのプログラムに組み込めます（`distillcw.dll` / `libdistillcw.dylib`、`distillcw.h`） | [integration.md](docs/ja/integration.md) |
| **モデル**（ONNX と `.dcwt`） | 自分のプログラムで使うデコーダー単体。入出力の約束、スペクトログラム、ストリーミングの状態を説明しています | [model.md](docs/ja/model.md) |
| **CoreS3 版のデコーダー**（プレビュー） | 同じ系統の小さいモデル（S1b）を M5Stack CoreS3 で動かし、IC-705 で受信している局を Wi-Fi 経由で解読します。PC は要りません | [cores3.md](docs/ja/cores3.md) |
| **学習** | モデルの蒸留と追加学習（PyTorch、GPU 1 枚） | [training.md](docs/ja/training.md) |

## 成績

どの数字もシミュレーションか合成バンドで測ったもので、測り方は [results.md](docs/ja/results.md) にあります。デモは、デコーダーがコピーした文字だけで運用します。

| | DistillCW | 比べる相手 |
|---|---|---|
| DX パイルアップ、同時に 10 局、AGN? でばらけない呼び出し局（1 時間あたりの交信数、10 分を 30 回） | **134** | 人間の運用者のモデル 133、完全なデコーダー 251 |
| Single、少数の局（60 回） | **115** | 人間 110、完全 141 |
| 日本から ARRL DX CW でラン、近くで別の JA 局 3 局がラン（1 時間あたりの有効な交信数、60 回） | **121** | 人間 123、完全 179 |
| W/VE のランナー 60 局がいる 40 m のバンドで S&P、どのランナーにもほかの JA 1〜5 局、JA のランナー 15 局、250 Hz 以内にさらに 1〜2 局（120 回） | 仮の推論で **55** | 人間 65、完全 89（30 回） |
| コンテスト用スキマー、ALL JA の 40 m 合成バンド 5 分 | ランナー **89 局中 89 局**をスポット。誤ったスポットは 376 件中 4 件 | |
| その速さ（Ryzen 7 3700X、9 スレッド） | 5 分を **26 秒**（実時間の 11 倍） | 0.4.0 は 112 秒 |

デモの数字は DistillCW 0.4.3 のもの（2026-12-23。無線機と同じく自局の送信中は受信機がミュートされ、人間のモデルはアプリと同じものを聞いて同じルールに従う条件）、スキマーの数字は 0.4.2 のものです。前の、やさしい条件では、DeepCW 自身のデコーダーはパイルアップで 1 時間 55 交信、Single で 38 交信でした（DistillCW 0.3.0 は 176 と 123）。モデル単体を DeepCW と比べると次のとおりです（1 クリップを 12 秒の窓 1 つで読む。2026-12-18）。

| | H0b | DeepCW |
|---|---|---|
| パラメータ数 | 96 万 | 360 万 |
| 遅れ | 最大約 1 秒（0.48 秒のチャンク、先読み 1 チャンク） | 12 秒の窓。文字の確定は 2〜3 秒後 |
| CPU（デコーダー 1 つ） | 音声 1 秒あたり約 1.5 ms | — |
| 強い信号（+20 dB、300 クリップ）で誤ったクリップ | 1（1 文字の抜け） | 0 |
| −15 / −16 dB での文字誤り率 | 14.0% / 26.1% | 19.7% / 42.3% |
| 3 / 6 / 10 局のパイルアップで目的局のコールを正しく読めた割合 | 93.7 / 87.5 / 76.0% | 72.6 / 78.1 / 59.4% |

## すぐに試すには

**アプリ**：[最新のリリース](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.4.3)から `DistillCW.exe`（Windows）か `.dmg`（macOS、Apple Silicon）をダウンロードし、サウンドカードを選んで ▶ Start を押します。最初に Demo を選ぶと、仮想のパイルアップをさばく様子を見られます。[Web 版](https://jl1nie.github.io/deepcw-distill/)なら、同じエンジンとモデルがブラウザで動きます。

**コンテスト用スキマー**：リリースの `distillcw-skim-<版>-…` を展開して、次を実行します。

```bash
distillcw-fake-spyserver                                    # 試すための ALL JA の合成バンド
distillcw-skim --spyserver 127.0.0.1:5555 --call YOURCALL   # 別のターミナルで。スポットは telnet の 7300 番
```

**コマンドライン**（Rust。録音の中の局をすべてデコードします）：

```bash
cd apps/distillcw && cargo run --release -p distillcw-cli -- recording.wav
```

**モデル**（Python。numpy と onnxruntime だけで動きます。`h0b_stream.onnx` はリリースページにあります）：

```bash
python scripts/stream_decode.py apps/distillcw/models/model_stream.onnx --wav recording.wav
```

**学習**：PyTorch が動く GPU が要ります。準備と、H0b を作ったコマンドそのもの（`models/s3/h0/cmd.sh`）は [training.md](docs/ja/training.md) にあります。

## ダウンロード

[DistillCW 0.4.3 のリリース](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.4.3)にあるもの：

| ファイル | 中身 |
|---|---|
| `DistillCW.exe` | Windows 用のアプリ。インストールせずに動きます |
| `DistillCW_<版>_x64-setup.exe` | Windows 用のアプリのインストーラー |
| `DistillCW_<版>_aarch64.dmg` | macOS（Apple Silicon）用のアプリ（公証していないので、アプリのガイドを参照） |
| `distillcw-skim-<版>-windows-x64.zip`、`-macos-aarch64.tar.gz` | コンテスト用スキマー（コマンドライン）と、それを試すための代わりの SpyServer |
| `distillcw-capi-<版>-windows-x64.zip`、`-macos-aarch64.tar.gz` | ロガー向けの C API：受信機のライブラリ（`distillcw.dll` / `libdistillcw.dylib` と静的ライブラリ）、`distillcw.h`、例（[組み込みの手引き](docs/ja/integration.md)） |
| `h0b_stream.onnx` ＋ `.json` | モデルのストリーミング版、ONNX Runtime 用（このリポジトリの `apps/distillcw/models/model_stream.onnx` と同じ。プログラムは同じチェックポイントの `models/s3/h0/h0.dcwt` を int8 で動かします） |
| `h0b.onnx` ＋ `.json` | モデルの全区間版。入出力は DeepCW の `model.onnx` と同じです |

0.1.0 のモデル st96la_c は [0.1.0 のリリース](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.1.0)にあります（`st96la_c_stream.onnx`、`st96la_c.onnx`）。CoreS3 のファームウェアは別の[リリース](https://github.com/jl1nie/deepcw-distill/releases/tag/cores3-v0.2.0)にあります。各版の変更点は [CHANGELOG.ja.md](CHANGELOG.ja.md) にあります。

## リポジトリの構成

```
apps/distillcw/     DistillCW（Rust。独立した Cargo ワークスペース）
  core/             エンジン：デコーダー、チャネル、スキマー、ピッカー、デモの仮想バンド
  cli/              distillcw-cli：WAV や IQ のファイルをデコードし、デモをコマンドラインで動かす
  skim/             コンテスト用スキマー distillcw-skim と distillcw-fake-spyserver
  capi/             C API（libdistillcw、distillcw.h）
  gui/              アプリ（Tauri 2 + Svelte 5）。web/ はその WebAssembly 版のエンジン
embedded/           CoreS3 版のデコーダー：tiny（no_std のモデル。アプリも使う）、
                    icom（IC-705 のネットワーククライアント）、cores3（ファームウェア）
models/s3/          今のモデルのチェックポイント、.dcwt、ONNX と、それを作ったコマンド
deepcw_distill/     学習（PyTorch）：モデル、データ、蒸留、書き出し
scripts/            検証、Python のストリーミング参照デコーダー、測定
docs/en, docs/ja    ドキュメント（英語が原本、日本語は翻訳）
```

## 現状

今の版は DistillCW 0.4.3（2026-12-23）です。デモを実際のバンドに近づけ（近くでランする他局、AGN? でばらけない呼び出し、デュープ、40 m のランナー 60 局の中での S&P）、Web 版は Firefox と iPhone でも音が出るようになりました。0.4.2 ではロガー向けの C API を加え、x86 ではコンテスト用スキマーが 2.5 倍速くなりました。モデルは 0.2.0 から H0b のままです。すべての版の変更点と、モデルの作り方は [CHANGELOG.ja.md](CHANGELOG.ja.md) と [training.md の 4.2 節](docs/ja/training.md#42-h0b-と-s1b今のモデルの作り方)にあります。

## ライセンスと謝辞

MIT（[LICENSE](LICENSE)）で、コードと学習済みモデルの両方に適用します。モデルは e04 さんの DeepCW（[e04/deepcw-engine](https://github.com/e04/deepcw-engine)、MIT）から蒸留しました。DeepCW はこのリポジトリには含めず、学習のときに `scripts/setup.sh` で取得します。モデルを使うときは、両方を明記してください。
