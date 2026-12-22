# deepcw-distill

[English](README.md) ・ この文書は英語版（原本）の翻訳です（2026-12-17 の版）。

[DeepCW](https://github.com/e04/deepcw-engine) から蒸留した小さなストリーミング CW（モールス）デコーダーと、それを使った DX パイルアップ向けのデスクトップの CW スキマー **DistillCW** です。

- **モデル**（H0b。DistillCW 0.2.0〜0.4.1 が使うもの）は、音声を 0.48 秒ずつ受け取りながらデコードします。大きさは DeepCW の約 4 分の 1 です。強い信号はほとんど誤りなく読み、弱い信号とパイルアップでは DeepCW より誤りが少なくなっています。
- **アプリ** DistillCW は、受信機の帯域にある CW をすべて同時にデコードする（Skimmer）か、1 局を追ってデコードし（Single）、パイルアップではピッカーがどの局を取るかを勧めます。Windows 版と macOS 版はダウンロードしてすぐに使えます。Linux ではソースからビルドしてください。インストール不要の [Web 版](https://jl1nie.github.io/deepcw-distill/)もあり、ブラウザで動きます。
- **CoreS3 版のデコーダー**（プレビュー）は、同じ系統の小さいモデル（S1b）を M5Stack CoreS3 で動かし、IC-705 で受信している局を Wi-Fi 経由で解読します。PC は要りません。

## 成績

10 分間の DX パイルアップのシミュレーションを、デコーダーがコピーした文字だけで自動運用したときの、1 時間あたりの交信数です。実際の無線機と同じく、自局の送信中は受信機がミュートされ、最後の符号からブレークインのディレイ（ここでは 0.3 秒）がたつまで聞こえません。呼ぶ局は、実際のパイルアップの録音と同じく、こちらが止めてから 0.4〜1.5 秒で呼び始めます（30 回の平均、Single は 60 回。2026-12-19）。

| デコーダー | Pileup、同時に 10 局 | Single、少数の局 |
|---|---|---|
| 理想（すべてのコールをすぐ完全に読む） | 274 | 137 |
| 人間の運用者のモデル（SNR に応じて聞き取り、40 Hz・6 dB 以内で重なったコールは区別できず、ときどき読み違える） | 197 | 129 |
| **DistillCW 0.3.0**（H0b） | **176**（理想の 64%、人間の 89%） | **123**（89%、95%） |
| DistillCW 0.1.0（st96la_c と当時のピッカー） | 158 | 97 |
| 同じアプリで DeepCW 自身のデコーダーを使った場合（0.1.0 のデモ。送信中もバンドが聞こえる条件） | 55 | 38 |

DistillCW 0.3.0 が誤ったコールで記録した交信は、Single の 60 回で 1 件、パイルアップでは 0 件でした。ブレークインのディレイは短くしてください。受信が戻る前に呼び始めた局は最初の短点が 1〜2 個欠け、残りが別の文字になり（JJ5WB が OJ5WB に読める）、アプリでも耳でも誤ったコールで記録してしまいます。（0.2.0 の 182 と 124 は、送信中もバンドが聞こえる条件で測った値です。）人間のモデルの仮定と、仮定を動かしたときの幅（パイルアップで 151〜246）は [results.md](docs/ja/results.md) にあります。

| | H0b（0.2.0） | st96la_c（0.1.0） | DeepCW |
|---|---|---|---|
| パラメータ数 | 96 万 | 92 万 | 360 万 |
| 遅れ | 最大約 1 秒 | 最大約 1 秒 | 12 秒の窓。文字の確定は 2〜3 秒後 |
| ストリーミングの状態 | 4.2 万値（167 KB） | 19.7 万値（786 KB） | — |
| CPU（音声 1 秒あたり） | 約 1.5 ms（1 スレッド） | 約 1.9 ms | — |
| 強い信号（+20 dB、300 クリップ）で誤ったクリップ | 1（1 文字の抜け） | 0 | 0 |
| −15 / −16 dB での文字誤り率 | 14.0% / 26.1% | 16.0% / 27.2% | 19.7% / 42.3% |
| 3 / 6 / 10 局のパイルアップで目的局のコールを正しく読めた割合 | 93.7 / 87.5 / 76.0% | 88.4 / 82.3 / 77.1% | 72.6 / 78.1 / 59.4% |

3 つとも同じ日に同じコードで、1 クリップを 12 秒の窓 1 つで読んで測りました。パイルアップでは、どのモデルも 50 Hz のチャネルフィルターを通して読んでいます。強い目的局が 1 局いるパイルアップでは、コールを正しく読めた割合は H0b が 95.8%、st96la_c が 99.0% です（96 クリップ中 3 クリップの差）。測り方と、ここまでに試したことは [docs/ja/results.md](docs/ja/results.md)（それより前の記録は [docs/ja/notes.md](docs/ja/notes.md)）にあります。

## どこから読むか

| したいこと | 読む文書 |
|---|---|
| 受信機の CW をデコードする | [アプリのガイド](docs/ja/app.md)：インストール、無線機との接続、Skimmer と Single、ピッカー、デモ |
| SpyServer からコンテストのバンド全体を受ける | [コンテスト用スキマー](docs/ja/app.md#11-コンテスト用スキマーコマンドライン)：telnet でロギングソフトにスポット、試すための ALL JA の合成バンドを流す代わりのサーバー |
| PC なしで M5Stack CoreS3 で CW をデコードする | [CoreS3 のガイド](docs/ja/cores3.md)：ファームウェアの書き込み、Wi-Fi と IC-705 の設定、使い方 |
| 自分のプログラムで CW をデコードする | [モデルの使い方](docs/ja/model.md)：入出力の約束、スペクトログラム、ストリーミングの状態、一部のモデルに要る初期化、Python と Rust の例 |
| ロガーなどリアルタイムのプログラムに組み込む | [組み込みの手引き](docs/ja/integration.md)：組み込み方の選び方（telnet のスポット、C API、Rust、モデル単体）、遅延の原因と仮の推論、送信中の扱い、CPU とスレッド、コピーの信頼度、Run と S&P で効いたこと |
| モデルをさらに学習させる | [学習](docs/ja/training.md)：準備、レシピ（st96la_c、H0b と S1b、試して採らなかったもの）、フラグ、モデルの評価のしかた |

### すぐに試すには

**アプリ**：[リリース](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.4.1)から `DistillCW.exe`（Windows）か `.dmg`（macOS、Apple Silicon）をダウンロードし、サウンドカードを選んで ▶ Start を押します。最初に Demo を選ぶと、仮想のパイルアップをさばく様子を見られます。[Web 版](https://jl1nie.github.io/deepcw-distill/)なら、同じエンジンとモデルがブラウザで動きます。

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

[DistillCW 0.4.2 のリリース](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.4.2)にあるもの：

| ファイル | 中身 |
|---|---|
| `DistillCW.exe` | Windows 用のアプリ。インストールせずに動きます |
| `DistillCW_<版>_x64-setup.exe` | Windows 用のアプリのインストーラー |
| `DistillCW_<版>_aarch64.dmg` | macOS（Apple Silicon）用のアプリ（公証していないので、アプリのガイドを参照） |
| `distillcw-skim-<版>-windows-x64.zip`、`-macos-aarch64.tar.gz` | コンテスト用スキマー（コマンドライン）と、それを試すための代わりの SpyServer |
| `distillcw-capi-<版>-windows-x64.zip`、`-macos-aarch64.tar.gz` | ロガー向けの C API：受信機のライブラリ（`distillcw.dll` / `libdistillcw.dylib` と静的ライブラリ）、`distillcw.h`、例（[組み込みの手引き](docs/ja/integration.md)） |
| `h0b_stream.onnx` ＋ `.json` | モデルのストリーミング版、ONNX Runtime 用（このリポジトリの `apps/distillcw/models/model_stream.onnx` と同じ。アプリは同じチェックポイントの `models/s3/h0/h0.dcwt` を int8 で動かします） |
| `h0b.onnx` ＋ `.json` | モデルの全区間版。入出力は DeepCW の `model.onnx` と同じです |

0.1.0 のモデル st96la_c は [0.1.0 のリリース](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.1.0)にあります（`st96la_c_stream.onnx`、`st96la_c.onnx`）。CoreS3 のファームウェアは別の[リリース](https://github.com/jl1nie/deepcw-distill/releases/tag/cores3-v0.2.0)にあります。

## リポジトリの構成

```
apps/distillcw/   アプリ DistillCW（Rust + Tauri）：エンジン、distillcw-cli、画面
deepcw_distill/   学習のコード（PyTorch）：モデル、データ、蒸留、書き出し
scripts/          検証、ストリーミングの参照デコーダー、デモの測定
docs/en, docs/ja  ドキュメント（英語が原本、日本語は翻訳）
```

## 現状

- DistillCW 0.4.2（2026-12-22）。モデルは同じです。新しく、ロガー向けの C API と、デコーダーをロガーに組み込む手引きを加えました（[組み込みの手引き](docs/ja/integration.md)）。デコーダーの仮の推論を使う S&P のデモも加えました（ラン局の最後の文字が、送り終えて 0.2 秒後に出ます）。こちらはスポットから、相手の CQ と交信の周期のどこかに着き、ゼロインします。機械だけで運用するときは、デコーダーが相手をコールで見つけ、自分でゼロインします。x86 ではコンテスト用スキマーが 0.4.1 の 2.5 倍速くなりました：ALL JA の合成バンド 5 分を、Ryzen 7 3700X の 9 スレッドで 26 秒（0.4.0 は 112 秒）、AVX2 がなくても 30 秒で処理し（AVX2 のない Atom では 0.4.0 より遅くなっていました）、スポットは同じです。既定で CPU の半分を使い、全部は使わないので、同じ PC のロガーは止まりません（[results](docs/ja/results.md)）。
- DistillCW 0.4.1（2026-12-21）。モデルは同じで、どのプログラムも Rust だけで int8 で動かすようになりました。ONNX Runtime はなくなり、アプリの実行ファイルは 43.7 MB から 16.6 MB になりました。デモの交信とスポットは以前と同じです。コンテスト用スキマーは 0.4.0 の 5 倍速くなりました（SIMD のレーン、そして int8）。ALL JA の合成バンド 5 分を 9 スレッドで 31〜34 秒で処理します。AVX2 のある x86 の CPU では int8 の内積に AVX2 を使います（[results](docs/ja/results.md)）。
- DistillCW 0.4.0（2026-12-21）。モデルは同じです。強い局（+20 dB 以上）を正しく読むようになりました。打鍵が 4 分の 1 を超える局を受信機の通過帯域と取り違え、その語間を自局の送信と見ていたためです。新しく、SpyServer から 40 m 全体を受けて telnet でロギングソフトにスポットを送るコンテスト用スキマー `distillcw-skim` と、それを試すための ALL JA の合成バンドを流す `distillcw-fake-spyserver` を加えました。そのバンドの 5 分間で、ランナーは全局（89 局中 89 局）をスポットし、誤ったコールは 376 件中 4 件でした（[results](docs/ja/results.md)）。
- DistillCW 0.3.0（2026-12-19）。モデルは同じです。アプリは、受信機の通過帯域が 40 dB 下がったことで自局の送信を判定し（IC-705 のネットワーク音声は送信中は無音になります）、その間はデコーダーに帯域のノイズを流すので、帯域の音が戻ったところを文字と読みません。デモは無線機と同じく、自局の送信からブレークインのディレイがたつまで受信機をミュートします。そのため交信数は 0.2.0 より低く、そのディレイで変わります（上の表）。CoreS3 のファームウェア 0.2.0 は、合わせた場所から 100 Hz 以内で、交信の両側と、CQ のあとに最初に呼んできた局を、タップなしで受けます。
- DistillCW 0.2.0、モデルは H0b（2026-12-18）。デモで同じシードの 0.1.0 と比べると、1 時間あたりの交信数はパイルアップで 20.6、シングルモードで 19.8 多くなりました。パイルアップではおよそ半分がピッカー、半分がモデルによるものです（[results.md](docs/ja/results.md)）。DistillCW 0.1.0（モデル st96la_c、2026-12-12）はそのリリースページに残しています。
- H0b は、過去 2 チャンクの `st120la` を、複数の送信を含む長いクリップで学習し、さらにキャリアと、flutter を含むフェージングで学習したものです。無音のあとの初期化なしで連続した音声を読めます（模擬交信のコーパスでの文字誤り率は 17.8%。初期化が必要だった以前のアプリの `st120la` は 29.9%）。数秒前に別の送信があったときに送信の頭が落ちることもなくなり、チューニングのキャリアを `0` と読むこともほとんどなくなり、弱いフェージングの信号をよく読みます。st96la_c は `apps/distillcw/models/st96la_c_stream.onnx` としてリポジトリに残しています。
- 今のモデル（アプリの H0b、CoreS3 の S1b）を作った手順と、各段階を決めた測定、試して採らなかったもの：[training.md の 4.2 節と 4.3 節](docs/ja/training.md#42-h0b-と-s1b今のモデルの作り方)。
- プレビュー：M5Stack CoreS3（ESP32-S3）単体で、IC-705 で受信している局を Wi-Fi 経由で解読するデコーダー（[インストールと使い方](docs/ja/cores3.md)、設計は [docs/ja/esp32.md](docs/ja/esp32.md)）。

## ライセンスと謝辞

MIT（[LICENSE](LICENSE)）で、コードと学習済みモデルの両方に適用します。モデルは e04 さんの DeepCW（[e04/deepcw-engine](https://github.com/e04/deepcw-engine)、MIT）から蒸留しました。DeepCW はこのリポジトリには含めず、学習のときに `scripts/setup.sh` で取得します。モデルを使うときは、両方を明記してください。
