# deepcw-distill：記録（整理中）

> 以前の README です。内容は `docs/ja/model.md`・`training.md`・`results.md` へ順に移します。最新の入口は [README.ja.md](../../README.ja.md) です。
>
> **2026-12-12 ごろ（DistillCW 0.1.0、モデル st96la_c）までの記録です。** 「最終モデル」は当時のもので、今のモデルはアプリが H0b、CoreS3 が S1b です（作り方と、そこまでに試したことは [training.md](training.md) の 4.2 節と 4.3 節）。

[DeepCW](https://github.com/e04/web-deep-cw-decoder)（CW/モールス符号のConformer-CTCデコーダ、約361万パラメータ）を教師にして、
小さな生徒モデルへ知識蒸留するためのコードです。生徒は教師と**同じ入出力形式**（`spectrogram [B,1,T,65]` → `log_probs [B,T',42]`）なので、
書き出したONNXはdeepcw-engineのサンプルやWifi Rig CTRLにそのまま差し替えられます。

教師モデルは [e04/deepcw-engine](https://github.com/e04/deepcw-engine)（MIT License）のものを使います。このリポジトリには含めず、`scripts/setup.sh` で取得します。

## まとめ：最終モデルと使い方

**最終モデルは st96la_c**（約 92 万パラメータ、DeepCW の約 4 分の 1）です。音声を 0.48 秒ずつ受け取って逐次デコードし（遅れは最大約 1 秒）、1 スレッドの CPU で動きます（音声 1 秒あたり約 1.6 ms）。強い信号の誤りは 0 で、−15 dB 付近の弱い信号やパイルアップでは DeepCW より誤りが少なくなっています（数値は「最終モデル：st96la_c」の節）。

| ファイル | 用途 |
|---|---|
| `export/st96la_c_stream.onnx`（＋ `.json`） | ストリーミング（逐次）デコード。DistillCW 0.1.0 に埋め込んだもの（`apps/distillcw/models/st96la_c_stream.onnx` と同じもの。いまのアプリは st120la） |
| `export/st96la_c.onnx`（＋ `.json`） | 全区間を一度に見るデコード。DeepCW の `model.onnx` と入出力の形が同じ |

リポジトリに入っているモデルは `apps/distillcw/models/` のストリーミング版だけです。ほかの ONNX と学習済みの重みは含めていません（`.gitignore`）。下の「使い方」で学習・書き出しをするか、DistillCW のリリースに含まれる実行ファイルを使ってください。

**デコードのしかた**（どれも 3200 Hz に変換してから 400〜1200 Hz の帯域を見ます。WAV のサンプリング周波数は任意）

1. **アプリ DistillCW**（Windows・macOS・Linux）：サウンドカードか WAV の音を、ウォーターフォールを見ながらデコードします。GitHub のリリースページに Windows 版（`DistillCW.exe` はそのまま実行、ほかにインストーラー）と macOS 版（Apple Silicon の dmg）を置いています。下の「アプリ DistillCW」の節を参照。
2. **コマンドライン**：WAV をデコードして、局（周波数）ごとに文字を出します。
   ```bash
   cd apps/distillcw && cargo run --release -p distillcw-cli -- recording.wav
   cargo run --release -p distillcw-cli -- recording.wav --single 700   # 700 Hz の 1 局だけ
   ```
3. **Python（numpy + onnxruntime だけ）**：ストリーミングモデルの参照実装です。1 局だけの音声向けです。
   ```bash
   python scripts/stream_decode.py apps/distillcw/models/model_stream.onnx --wav recording.wav
   ```
4. **DeepCW の差し替え**：全区間版は DeepCW と入出力の形が同じなので、deepcw-engine のサンプルにも渡せます。
   ```bash
   cd third_party/deepcw-engine/examples/python
   python decode_morse.py --model ../../../../export/st96la_c.onnx --metadata ../../model.onnx.json --wav test.wav
   ```
   ただし st96la_c は過去しか見ない（因果的な）モデルで、出力が最大約 1 秒遅れます。サンプルの窓の継ぎ合わせはこの遅れを前提にしていないので、録音の最後や窓の境目の文字が欠けます（例：`CQ CQ DE JA1ABC` が `CQ CQ DE JA`。同じ WAV をストリーミング版に通すと全部読めます）。デコードには 1〜3 のストリーミング版を使ってください。

## 教師モデルの構造（model.onnx から読み取ったもの）

```
spectrogram [B,1,T,65]   3200Hz, STFT 256/48, 400–1200Hz, noise_q90_log1p
 └ Conv2d 3x3 1→32  stride(2,2) ─ GroupNorm(8) ─ ReLU   (int8 QDQ)
 └ Conv2d 3x3 32→64 stride(1,2) ─ GroupNorm(8) ─ ReLU   (int8 QDQ)
 └ Conv2d 3x3 64→96 stride(1,2) ─ GroupNorm(8) ─ ReLU   (int8 QDQ)   → [B, T/2, 96×9]
 └ Linear 864→192 ─ LayerNorm ─ +sinusoidal PE
 └ Conformer ×6 (d=192, 6 heads×32, FFN 384 macaron×0.5, conv k=17 GLU/SiLU, final LN)
 └ LayerNorm ─ Linear 192→42 ─ LogSoftmax                    (CTC, blank=41)
```

`deepcw_distill/teacher.py` はONNXの重みをPyTorchに読み込み、GPUで教師を動かします。
`scripts/verify_teacher.py` で、+30〜−14dBの各SN比でONNX Runtimeと一致することを確認できます（argmax一致100%、最大誤差 1e-4〜1e-3程度）。
前段のint8 QDQは活性化がuint8（ゼロ点0）なので、`0〜255×scale` でクランプする疑似量子化を再現しています。

## 計画

| 段階 | 内容 | 目安 |
|---|---|---|
| 0 | 教師の再現を確認（verify_teacher） | 数分 |
| 1 | **`svd32` / `svd24`**：教師をSVDで低ランク化して初期値にし、蒸留で仕上げる | 短時間で収束する見込み |
| 2 | `s128x6`（約163万）・`s96x6`（約92万）をゼロから蒸留して比較 | 7900 XTXで各数時間〜半日 |
| 3 | **ストリーミング生徒（`st96` / `st128`）**：チャンク長（＝先読み）を変えて遅延と精度の関係を見る | 各数時間 |
| 4 | 実録音（ラベルなし）を `--real-dir` で混ぜてKLのみで追加学習 | |
| 5 | ONNX書き出し＋MatMul int8量子化、SN比スイープで教師と比較 | |

### 損失

```
L = α·CTC(生徒, 合成ラベル) + (1−α)·τ²·KL(教師_τ ‖ 生徒_τ)   フレーム単位
```

- 既定値は α=0.3, τ=2。出力ストライドを教師と同じにしているので、フレームが1対1で対応します。
- `--blank-weight` で教師がほぼ確実にblankのフレームのKLを軽くできます（大半のフレームがblankなので）。
- `--kd-max-snr` を指定すると、そのSN比を超える合成クリップではKLを使わずCTCだけで学習します（既定は無効）。

### 生徒のプリセット

| preset | d_model | 層 | heads | frontend | パラメータ |
|---|---|---|---|---|---|
| teacher | 192 | 6 | 6 | 32/64/96 | 3,614,346 |
| s128x6 | 128 | 6 | 4 | 24/48/64 | 1,625,874 |
| s128x4 | 128 | 4 | 4 | 24/48/64 | 1,123,346 |
| s96x6 | 96 | 6 | 4 | 16/32/48 | 919,002 |
| s64x6 | 64 | 6 | 4 | 16/32/32 | 419,994 |

弱い信号には長い文脈が効いていると考えられるので、層の数より幅を先に削っています。

### SVD低ランク生徒（`--preset svdR`）

教師の構造はそのままに、エンコーダの射影（FFN、アテンションのin/out、畳み込みモジュールのpointwise）をすべて
`W ≈ B·A`（ランクR）に分解し、教師の重みから切り詰めSVDで初期化します（`deepcw_distill/svd_init.py`）。
前段の畳み込み・正規化・depthwise畳み込み・出力層は教師からそのままコピーし、前段は勾配が流れるよう疑似量子化なしのfloatで動かします。

学習なし（SVDで切り詰めただけ）の誤り率です。合成CW 60本、11.5秒の窓1回、greedyデコード。

| preset | パラメータ | 0dB | −10dB | −13dB | −15dB |
|---|---|---|---|---|---|
| 教師 | 3,614,346 | 0% | 0.34% | 4.95% | 24.2% |
| svd64 | 1,992,330 | 0% | 0.45% | 5.52% | 26.9% |
| svd48 | 1,568,394 | 0% | 0.45% | 5.29% | 27.1% |
| svd32 | 1,144,458 | 0% | 0.45% | 6.08% | 29.4% |
| svd24 | 932,490 | 5.86% | 2.59% | 9.23% | 37.2% |
| svd16 | 720,522 | 36.6% | 33.9% | 40.3% | 68.9% |

ランク32まではほぼそのまま使え、24以下で崩れ始めます。崩れた分を蒸留で取り戻せるかが段階1の確認点です。
参考として、CPUで30ステップだけ回した `svd32` をint8化すると1.8MBになり、評価は教師とほぼ同じでした（`evaluate` で−13dB 4.1%、教師3.8%、40本）。

### ストリーミング生徒（`--preset st96` / `st128`）

アプリの現状（12秒の窓を1秒ごとに全部推論し直す）をやめ、チャンクごとに新しい分だけを計算します。

| 部品 | 教師 | ストリーミング生徒 |
|---|---|---|
| 前段の畳み込み | 時間方向に左右1フレームずつ、GroupNorm（時間方向にも統計を取る） | 過去2フレームだけを見る因果畳み込み、BatchNorm（推論時はフレームごと） |
| 位置エンコーディング | 先頭からの絶対位置（sin/cos） | RoPE（相対位置。キャッシュとの相性がよい） |
| アテンション | 窓全体 | チャンク注意：自分のチャンク全体＋過去 `left_chunks` チャンク |
| depthwise畳み込み | 左右対称 k=17（1層8フレーム、6層で約1.4秒先読み） | 因果 k=15（先読みなし） |

既定はチャンク16フレーム（0.48秒）、過去10チャンク（4.8秒）です。先読みは同じチャンク内の残りフレームだけなので、
**遅延 ≈ チャンク長 0.48秒 ＋ STFTの先読み 40ms** になります。

- `deepcw_distill/streaming.py` の `StreamingStep` が1チャンクずつ推論します。前段・K/V・depthwiseの状態を入出力として持つので、
  **入出力の形が固定**のONNXになります（Core MLでも固定形状のまま使えます）。
- `scripts/check_streaming.py` で、チャンクごとの推論が全系列の推論と一致することを確認できます（手元では最大誤差1e-6、argmax一致100%）。
- 速さ（未学習のst96、1スレッドCPU、ONNX Runtime）：**1チャンク約2.0ms＝音声1秒あたり約4.2ms**。
  今の方式（12秒の窓を毎秒推論し直す）は教師で1秒あたり約63msなので、約1/15です。
- 生徒は教師より遅れて文字を出しやすいので、`--kd-delay D` で「生徒のフレームt」と「教師のフレームt−D」を比べるようにできます。
  既定は0なので、ストリーミングでは4前後から試してください。CTCの重み `--alpha` も0.5程度に上げるのがおすすめです。
- 正規化（ノイズレベルの推定）は、学習では従来どおりクリップ全体から、推論では `scripts/stream_decode.py` が過去6秒のバッファから推定します。
  この差による劣化は `stream_decode.py --synthetic` で確認できます。
- 長い連続音声では、雑音だけの区間が数秒続くと、その後に来た強い信号でも何も出さなくなります（全区間推論でも同じなので、モデルの性質です。学習は 12 秒以下のクリップで、信号は先頭近くから始まるため）。
  `stream_decode.py` の `StreamingDecoder` は、文字が 4 秒出ないと状態をゼロに戻し、直前の 2 チャンク（約 1 秒）を流し直します（`--reset-after`、0 で無効）。
  QSO シミュレータ（10 分、シード 0）で st96la_c は 24 → 126 QSO/h、合成クリップの CER は変わりません。（旧プロトコルでの値。下の注を参照）

### 最終モデル：st96la_c（2026-12-12）

DX ペディションのパイルアップで、スキマー（局ごとに 800 Hz へずらし、50 Hz の FIR を通すチャネル）の後段に置く前提のモデルです。経緯と判断の理由は `docs/training_plan.md` にあります。

| 項目 | 内容 |
|---|---|
| ファイル | `export/st96la_c.onnx`（全区間）、`export/st96la_c_stream.onnx`（ストリーミング）、学習済みの重みは `runs/st96la_c/best.pt` |
| 大きさ | 約 92 万パラメータ（st96 と同じ構造。最上位の層だけが次のチャンクを見る） |
| 遅れ | 最大約 1 秒（チャンク 0.48 秒 + 先読み 0.48 秒） |
| 速度 | 1 スレッドの CPU で、音声 1 秒あたり 1.6 ms |
| 入出力 | 42 クラス。DeepCW の差し替えとしてそのまま使える（内部の出力は 46 クラスで、プロサインを 1 トークンとして扱う） |

学習の手順（いずれも前の段階の重みを `--init` で引き継ぐ）：

```bash
export JTDX_ALLCALL7=$HOME/src/WSJT-X/ALLCALL7.TXT     # パイルアップに実在のコールサインを使う
AUG="--farnsworth 0.05 1.8 --norm-causal 0.3 --norm-jitter-p 0.5 --norm-jitter 1.0 --teacher-amp --compile --eval-w1aw data/w1aw/eval.npz"
# 1 段目：雑音の正規化の揺らし、短めの語間、連結プロサイン、カットナンバー
python -m deepcw_distill.train --preset st96 --out runs/st96n --init runs/st96/best.pt --alpha 0.5 --kd-delay 4 --lr 5e-4 --steps 40000 $AUG
# 先読み 1 チャンク + プロサイントークン（1 万ステップ時点を採用）
python -m deepcw_distill.train --preset st96la --prosign-tokens --out runs/ab_st96la --init runs/st96n/best.pt --alpha 0.5 --kd-delay 4 --lr 3e-4 --warmup 500 --steps 20000 --seed 11 $AUG --keep-every 5000
# スキマーのチャネル（AFC + FIR）の音とパイルアップ
python -m deepcw_distill.train --preset st96la --prosign-tokens --out runs/st96la_c --init runs/ab_st96la/step10000.pt \
  --alpha 0.5 --kd-delay 4 --lr 3e-4 --steps 25000 --pileup-frac 0.15 --channel-synth 0.5 --channel-err 22 \
  --ctc-gate 0.3 --ctc-gate-scope pileup --eval-pileup 48 --seed 13 $AUG
```

結果（DeepCW は全区間を一度に見た値。CER は %）：

| 評価 | st96la_c | DeepCW |
|---|---|---|
| 強い信号 +20 dB、300 クリップ | **0.00**（誤り 0 件） | 0.00 |
| 35〜40 wpm、雑音なし | 0.00 | 0.00 |
| W1AW 実録音、雑音なし、13〜40 wpm | 0.09〜0.59 | 0〜0.09 |
| 合成 −14 / −15 / −16 dB | 9.7 / **14.1** / **27.9** | 9.7 / 18.5 / 45.8 |
| 雑音だけのときに出た文字 | 0 文字 / 分 | 0.1〜0.3 文字 / 分 |

AFC + 50 Hz FIR を通したときの、目的局のコールサインの正解率（192 シーン、`scripts/eval_pileup.py`）：

| シーン | st96la_c | DeepCW + FIR |
|---|---|---|
| 1 対 1 の QSO 雑音なし / −10 dB | 90.5 / **60.0** | 90.5 / 45.0 |
| 3 / 6 / 10 局のパイルアップ | **89.6 / 84.4 / 83.3** | 74.0 / 66.2 / 66.2 |
| 強い目的局 / 弱い目的局 | **96.4 / 59.4** | 72.4 / 50.5 |

- 誤ったコールサインは、パイルアップで DeepCW + FIR の約半分です（6 局で 1 シーンあたり 0.17 個、DeepCW は 0.39 個）。
- **FIR は必須です。** 帯域全体（400〜1200 Hz）をそのまま入れると、6 局で 17% まで下がります。
- W1AW の 10 wpm（ファーンズワース方式の練習）は読めません。実運用にないので対象外です。
- 同じ周波数で後から呼ぶ局は、評価で数えません。読めても正解にせず、誤りとしても数えません。

**候補だった st96la_l50 を採らなかった理由**（2026-12-13）：st96la_c から、雑音の区間を挟む 36 秒のクリップを 50% 混ぜて 2 万ステップ追加学習したモデルです（`--long-frac 0.5 --long-dur 36 --channel-bp 0.8 --lr 2e-4 --seed 19`、ほかは st96la_c と同じ）。合成クリップでは弱い信号が少し良くなりました（−15 / −16 dB で 13.4 / 24.7%）が、AFC + 50 Hz FIR を通したパイルアップでは強い信号が悪くなりました。強い信号の誤りは致命的なので、st96la_c を残しています。

| AFC + 50 Hz FIR（192 シーン、`runs/pileup_l50.log`） | st96la_c | st96la_l50 |
|---|---|---|
| 強い目的局：コールの正解率 / CER | **96.4% / 0.8%** | 92.7% / 3.3% |
| 6 / 10 局のパイルアップ：正解率 | **84.4 / 83.3%** | 81.8 / 80.7% |
| 弱い目的局 / 混信あり：正解率 | 59.4 / 83.3% | 62.5 / 95.8% |
| DistillCW のデモ（10 分、旧プロトコル・旧ピッチ分布）：Pileup / Single | **210** / 132 QSO/h | 174 / 144 QSO/h |

#### 学習の主なフラグ（今回追加したもの）

- `--prosign-tokens`：BK、KN、AR、SK を 1 つの出力クラスにします（46 クラス）。書き出すときに 42 クラスへ戻します（`prosign.py`）。
- `--preset st96la`：最上位の層だけが次のチャンクも見ます（`lookahead_chunks=1`）。
- `--channel-synth P`：普通のクリップの割合 P を、スキマーのチャネル（800 Hz へずらし、40〜100 Hz の FIR）を通して学習します。周波数のずれは `--channel-err` に従います。
- `--pileup-frac`、`--channel-err`、`--ctc-gate`：パイルアップのシーンを混ぜます。CTC ゲートは、DeepCW に目的局だけを聞かせても読めないクリップを、正解ラベルの学習から外します。
- `--norm-causal`、`--norm-jitter-p`、`--norm-jitter`：生徒の雑音の正規化を、推論と同じ「過去 6 秒」から推定したり、ランダムに揺らしたりします。
- `--farnsworth P MAX`：ファーンズワース方式のクリップの割合と、間隔の伸ばし方の上限です。
- `--select strong`（標準）：最良の重みを、強い信号の評価の平均 CER で選びます。全体の平均 CER は同点に近いときの判定だけに使います。
- `--zerobeat-frac P`、`--zb-no-kd`：パイルアップのシーンのうち割合 P を、ほとんどの局がゼロビートで呼ぶ DX のパイルアップにします（`pileup.py: _make_zerobeat`）。目的局と同じ高さの局が重なって区別できないクリップでは、DeepCW にも混ざった音を聞かせます。`--zb-no-kd` では、そのクリップで DeepCW の出力を真似させません。st96la_c からの追加学習（P = 0.5、および 0.15 + `--zb-no-kd`）は、合成の強い信号で 0.1〜0.2% の誤りが残り、デモの QSO/h も上がらなかったので採用していません。区別できない重なりの判定は、当初の 40 Hz・6 dB（ゼロビートの場面の 72%）から、ビート音でも聞き分けられない 10 Hz・3 dB（22%）に改めました（`pileup.MASK_HZ`、`MASK_DB`）。
- `--preset st120la`：次元 120・4 層（約 96 万パラメータ）。st96la とほぼ同じ重みの数で、ストリーミングの状態が 17% 小さくなります（ESP32 の SRAM 向け）。ROCm では `--compile` を付けると NaN が出るので、付けずに学習します。
- `--init`：重みだけを引き継ぎます（最適化器は新しく作ります）。`--keep-every N`：N ステップごとに重みを残します。

### 合成データ（`deepcw_distill/synth.py`）

学習中にその場で生成します。速度12–40WPM、長点比2.6–3.6、手送りのばらつき、Farnsworth風の間隔、立ち上がり2–8ms、
トーン450–1150Hzとドリフト、QSB、QRN（インパルス）、6dB以上弱いQRM、信号なしクリップ（3%）。
SN比は−18〜−6dBが60%、−6〜+10dBが30%、+10〜+40dBが8%、雑音なし（99dB）が2%で、弱い側に重みを置いています。
+10dBまでしか入れていなかったときは、生徒が強い信号を読めませんでした（st96の6000ステップで、+30dBのCER 73%、雑音なし 99.7%。教師は0%）。クリップ長はバッチごとに4/8/12秒から選びます。

### 実際の送信による評価セット（W1AW、`deepcw_distill/w1aw.py`）

ARRLが公開しているW1AWのコード練習（MP3とその本文テキスト）から、11.5秒以下の区間と正解テキストの組を作ります。
合成データにない、実際の送信の符号の癖を評価に入れるためのものです。ファイルの権利はARRLにあるので、`data/`（gitignore済み）に置いて配布しないでください。

1. 教師で1回分の音声全体をデコードし（12秒の窓を6秒ずつずらす）、文字ごとの時刻を得ます。
2. 本文を41文字に揃えます。語彙にない記号（`=` `<` `-` `'` など）は略符号として送られるので、それを含む単語は区間に入れません。
3. 本文と教師の出力を対応づけ、単語の切れ目（音声の無音区間の中央）で切ります。
4. 教師の出力と本文の食い違いが10%（`--max-mismatch`）を超える区間は捨てます。本文と音声のずれを除くためですが、教師が読めている音声に少し偏ります。

10〜40WPMの各1回分（20WPMのみ2回分、合計約7,400秒）で812区間・14,000文字になり、きれいな音声での教師のCERは0.04%でした。
5WPMと7.5WPMは文字の間隔が単語の間隔ほど長い送り方（Farnsworth）で、教師が文字ごとに空白を入れてしまう（5WPMでCER約55%）ため、既定では取得しません。

雑音は合成の評価セットと同じ方法（`noise_for_snr`）で加え、SNR 99はきれいな録音そのままです。教師のCER（ONNX、200区間）：

| SNR | clean | 0dB | −10dB | −13dB | −15dB |
|---|---|---|---|---|---|
| 教師 | 0.09% | 0% | 1.49% | 12.8% | 41.6% |

−13dB以下では合成の評価セット（−13dB 4.95%）より悪くなっています。

## セットアップ（Radeon RX 7900 XTX / ROCm）

1. ROCm版PyTorchを入れる。7900 XTX（gfx1100）はROCmの公式サポート対象です。コマンドは [pytorch.org](https://pytorch.org/get-started/locally/) で「ROCm」を選んで表示されるものを使ってください。
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/rocmX.Y   # X.Y は pytorch.org の表示に合わせる
   pip install -r requirements.txt
   ```
2. 教師モデルの取得と確認
   ```bash
   bash scripts/setup.sh
   python scripts/verify_teacher.py
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   ROCmでもPyTorchのデバイス名は `cuda` です。

## 使い方

```bash
# SVD低ランク生徒（教師から初期化するので学習率は低め）
python -m deepcw_distill.train --preset svd32 --out runs/svd32 --lr 3e-4 --warmup 1000 --steps 30000
python -m deepcw_distill.train --preset svd24 --out runs/svd24 --lr 5e-4 --warmup 1000 --steps 50000

# ゼロから学習（bf16、ワーカー8）
python -m deepcw_distill.train --preset s128x6 --out runs/s128x6 --batch 64 --workers 8

# 局所アテンション（過去6秒・先読み0.9秒、1フレーム30ms）
python -m deepcw_distill.train --preset s128x6 --attn-left 200 --attn-right 30 --out runs/s128x6_local

# 実録音を20%混ぜて追加学習
python -m deepcw_distill.train --preset s128x6 --resume runs/s128x6/last.pt --real-dir ~/cw_recordings --real-frac 0.2 --out runs/s128x6_real

# ストリーミング生徒（チャンク0.48秒、過去4.8秒）
python -m deepcw_distill.train --preset st96 --out runs/st96 --alpha 0.5 --kd-delay 4
python -m deepcw_distill.train --preset st96 --chunk 8 --out runs/st96_c8 --alpha 0.5 --kd-delay 4   # 0.24秒

# ONNXに書き出し（int8版も）。ストリーミング生徒は *_stream.onnx も出力
python -m deepcw_distill.export runs/st96/best.pt --out export/st96.onnx --int8
python scripts/check_streaming.py --checkpoint runs/st96/best.pt
python scripts/stream_decode.py export/st96_stream.onnx --wav some_cw.wav
python scripts/stream_decode.py export/st96_stream.onnx --synthetic 80 --snr -12

# 通常のONNXに書き出し（int8版も）
python -m deepcw_distill.export runs/s128x6/best.pt --out export/s128x6.onnx --int8

# 教師と比較（CPU、ONNX Runtime、SN比スイープ）
python -m deepcw_distill.evaluate third_party/deepcw-engine/model.onnx export/s128x6.onnx export/s128x6_int8.onnx

# W1AWの評価セットを作る（速度ごとに新しい順に2回分。--skip N で古い回を取れば学習用に分けられる）
python -m deepcw_distill.w1aw fetch --out data/w1aw/raw --per-speed 2
python -m deepcw_distill.w1aw build --raw data/w1aw/raw --out data/w1aw/eval.npz --device cuda

# W1AWで評価（学習中のログ、ONNX比較、ストリーミング推論）
python -m deepcw_distill.train --preset st96 --out runs/st96 --alpha 0.5 --kd-delay 4 --eval-w1aw data/w1aw/eval.npz
python -m deepcw_distill.evaluate third_party/deepcw-engine/model.onnx export/st96.onnx --w1aw data/w1aw/eval.npz --snrs 99,0,-10,-13,-15
python scripts/stream_decode.py export/st96_stream.onnx --w1aw data/w1aw/eval.npz --snr -10
```

- `--eval-w1aw` を付けると、評価のたびに `log.jsonl` に `w1aw_cer`（既定はSNR 99, −10, −13で256区間）と教師の値が加わります。12 wpm 未満（ファーンズワース方式の練習）は除きます（`--eval-w1aw-min-wpm`）。雑音なしの値は、`best.pt` を選ぶときの強い信号の評価に含まれます。
- MP3の読み込みには `soundfile`（requirements.txtに追加済み）を使います。ffmpegは不要です。

- 学習中は2000ステップごとに固定の評価セット（雑音なし、+30, +10, −10〜−16dB）と、強い信号・連結プロサイン・35〜40 wpm の評価セットで CER を測ります。強い信号の成績が最良の EMA 重みを `best.pt` に保存します（`--select strong`）。ログは `runs/*/log.jsonl` です。
- ROCmで `--amp bf16` が不安定なら `--amp fp16` を試してください。`--compile` は任意です。
- 学習の速さは CPU側のデータ生成で決まることがあります。`it/s` が伸びない場合は `--workers` を増やしてください。

## アプリ DistillCW（`apps/distillcw`、Rust + Tauri）

ストリーミング生徒を CW スキマーとして動かすデスクトップアプリです。名前は本家 DeepCW と区別するため DistillCW にしています（画面は `distillcw`、コマンドラインは `distillcw-cli`、エンジンのクレートは `distillcw-core`）。Rust（ort = onnxruntime を静的リンク）と Tauri 2 + Svelte 5 で書いてあり、Windows・macOS・Linux で動きます。モデル（`apps/distillcw/models/model_stream.onnx`、現在は st120la。st96la_c は同じフォルダの `st96la_c_stream.onnx`）は実行ファイルに埋め込んであり、exe 1 つで動きます。

**入手**：GitHub のリリースページにあります。Windows 版の `DistillCW.exe` はそのまま実行でき、`DistillCW_<版>_x64-setup.exe` はインストーラーです。macOS 版 `DistillCW_<版>_aarch64.dmg` は Apple Silicon 用です（Intel Mac は ort に静的リンク用の onnxruntime がないため対象外）。公証していないので、初回は `xattr -dr com.apple.quarantine /Applications/DistillCW.app` で隔離属性を外してください。タグ `distillcw-v*` を push すると `.github/workflows/distillcw-release.yml` がビルドして添付します。

**使い方**

1. 入力を選びます：サウンドカード（リグの受信音）、WAV ファイル、デモ。
2. ▶ Start で始めます。WAV とデモは 1× のとき音も出ます（⚙ で出力デバイスを選べます）。
3. 受信のしかたを選びます。
   - **Skimmer**：帯域（既定 300〜1200 Hz）に現れた局すべてにチャネルを開き、AFC で追いながら並行してデコードします。20 秒聞こえない局のチャネルは閉じます。
   - **Single**：帯域全体を聞き、最初に現れた局（同時なら一番強い局）をつかんで AFC と 50 Hz のフィルタで 1 局だけデコードします。5 秒聞こえなければ離し、次の局を待ちます。ウォーターフォールをクリックすると、その周波数に固定します。

**画面**

- 上：ウォーターフォール（30 秒、帯域とチャネルを重ねて表示）。チャネルの印をクリックすると Channel に出ます。
- 中：Channel。選んだチャネルのデコーダー入力と全文。ピックした局ならコールを見出しに大きく出します（× でチャネルを閉じる）。ピッカーが局を勧めると、そのチャネルに切り替わり、次の局を勧めるまでそのままです（クリックで一時的にほかを見られます）。
- 中（その隣）：Pick。ピッカーの勧め（取るべきコール、断片なら `JA3?`、呼ぶ局が途切れて何も取れなければ `AGN?`）と、今のラウンドで取れたコールと断片を呼んできた順に表示します（開始からの秒数、周波数、レベル、いちばん自信のない文字の確信度。90% 未満は色を変えます）。受信だけの入力では、帯域全体で 1.6 秒文字が出なかったあとの最初の文字でラウンドを区切ります。
- 下：ログ。周波数ごとに 1 行で、送信ごとに右へ追記するので、1 つの交信が左から右へ読めます。15 秒途切れたら次の行、60 秒聞こえない行は隠します（Old で表示）。コールサインは強調し、**デコーダーの確信度が 60% 未満の文字は薄く点線の下線**で示します（マウスを載せると確信度）。

**デモ**：仮想の運用を、デコーダーがコピーした文字だけを使って自動で進めます。こちらは XX9DX、送信は 30 wpm（⚙ で変更）。

- **Pileup**：待ち 60 局、毎分 6 局到着、同時に最大 10 局のパイルアップを Skimmer でさばきます。
- **Single**：呼ぶ局が少ない（毎分 2 局）運用を Single のデコーダーでさばきます。
- 交信の流れは CQ → 相手のコール → `CALL 5NN` → 相手の `5NN TU` など → `TU`（自局のコールは 3〜5 交信ごと）。コールを 1〜2 文字間違えて送ると、相手は自分のコールを打ち返します（`DE` やレポートは付くことも付かないこともある）。こちらは取れたコールで `CALL 5NN` を送り直し、合っていれば相手は `TU` だけを返すので、`TU 自局` で次へ回ります。違っていれば相手はまたコールを打ち返します（こちらの送り直しは 3 回まで、その後は `AGN?`）。正しいコールでも、確認のためにコールを付けて返す局がいます（`R CALL 5NN`）。返事にコールらしい語が混じっていれば（送ったコールと 3 文字以上違っても）記録せず送り直し、レポートか訂正後の `TU` を受け取ってから記録します。
- 呼ぶ局のピッチ：7 割は自局の周波数（ゼロビート、±30 Hz）、残りは帯域内にわざと外して呼びます。Pileup は 850 Hz を中心に ±650 Hz（エンジンが聞ける 1550 Hz までの全域）、Single は 500 Hz のクリスタルフィルターを想定して ±250 Hz。
- 呼ぶ局のコールサインは、JTDX の ALLCALL7.TXT があれば 9 割をそこから取ります（`C:\JTDX64\…\share\jtdx` などを自動で探す。`JTDX_ALLCALL7` で指定も可）。オペレータはこの一覧を照合に使いません（答えを見ることになるため）。
- 応答中の局は、ログとチャネル一覧で色を変え、ログの一番上に出します。交信を記録すると、その行はログから消えます。
- 画面には、オペレータの送信、統計、交信ログ、実際に送信している局（正解）を表示します。
- デモの Pick は自分の送信の終わりでラウンドを区切り、取れたコールごとに正解（✓、✗ と本当のコール）と、呼んだのに取れなかった局（missed）を表示します。

10 分のデモ（シード 0、`distillcw-cli --demo 10 [--few]`、送信 30 wpm）での交信数：Pileup 156 QSO/h、Single 84 QSO/h（理想デコーダーではそれぞれ 276、114）。Pileup をシード 0〜9 で 10 分ずつ回すと、同時に呼ぶ局 10 局で 161 QSO/h、3 局で 149 QSO/h、誤ったコールの記録はどちらも 0 件（各約 250 交信）。`--score` で、受信した語を正解と照合して分類できます（正しい／誤デコード／隣の局／何もない）。誤デコードのほとんどは、60 Hz 以内に別の局が同時に呼んでいるときに起きます。

**元の DeepCW との比較**（2026-12-13、10 分のデモ、Pileup は 30 回・Single は 20 回の平均、ピッカーは `--reliable-first --no-twice`、単語の終わりは信号で判定）。DeepCW のデコード処理（deepcw-engine の `decode_morse.py`：12 秒の窓を 1 秒ごとに読み、事後確率をつなぎ合わせ、2 秒遅れで文字を確定）を `core/src/stitch.rs` に移しました。`--model` に DeepCW のモデル（状態を持たない全区間モデル）を渡すと、こちらが使われます。信号の検出、周波数の追従、ピッカーは DistillCW と同じで、デコーダーだけが違います。DeepCW には文字ごとの確信度がないので、すべて 1.0 とします（`DISTILLCW_DEEPCW_CONF=1` で事後確率を使えます）。同じ音声で Python 版と同じ文字列になることを `tests/stitch.rs` で確かめられます。

| デコーダー | Pileup 10 局 | Pileup 3 局 | Single |
|---|---|---|---|
| 理想デコーダー（`--oracle`） | 277.8 | 263.4 | 131.7 |
| **DistillCW（st96la_c）** | **167.8（60%）** | **168.0（64%）** | **100.8（77%）** |
| DeepCW `model_narrow.onnx`（`--bw 900`） | 54.8（20%） | 45.6（17%） | 35.4（27%） |
| DeepCW `model_narrow.onnx` + 50 Hz | 51.6（19%） | 37.6（14%） | 38.4（29%） |
| DeepCW `model.onnx` + 50 Hz | 51.6（19%） | 45.8（17%） | 29.4（22%） |

（括弧内は理想デコーダーに対する割合、単位は QSO/h。誤ったコールの記録は Single の DistillCW で 1 件、ほかは 0 件。）DeepCW は文字の確定が 2〜3 秒遅れ、確信度がないので崩れたコールにもすぐ応答します。そのため、最初に違うコールを選ぶ回数が DistillCW の 2〜6 倍、AGN? が 1.5〜2 倍になります。

**しきい値と訂正の扱い**（2026-12-13）。応答するコールに求める確信度（ピッカーの θ）は、Pileup で 0.7、Single で 0.5 を既定にしました（`Picker::THETA_PILEUP`、`THETA_SINGLE`。CLI は `--theta` で変えられます）。下げすぎると違うコールへの応答が増えますが、訂正 1 回にかかる時間は、それで減る AGN? 1 回とほぼ同じです。また、訂正を送ったあとは、局の「TU」だけで交信を成立させます（訂正が正しければ局は TU だけを返し、レポートが来るのはコールをもう一度送り返しているときです。「JK1JH 5NN」の前半が崩れて「H 5NN」と読め、誤記録になった例がありました。`DISTILLCW_TU_AFTER_CORR=0` で以前の扱い）。

理想デコーダーには、人間でも区別できない重なりを読めなくする制限を付けられます（`DISTILLCW_ORACLE_MASK=HZ,DB`：その語の送信中に、周波数差 HZ 未満で DB 以内の強さの局が重なっていれば、その語は読めない）。ビート音で聞き分けられない範囲として 10 Hz・3 dB を「現実的な上限」とします。

| 10 分のデモ（QSO/h） | Pileup 10 局（30 回） | Pileup 3 局（30 回） | Single（60 回） |
|---|---|---|---|
| 理想デコーダー | 277.8 | 263.4 | 138.6 |
| 現実的な上限（`DISTILLCW_ORACLE_MASK=10,3`） | 269.2 | 257.0 | 134.0 |
| **DistillCW（θ 0.7 / 0.5、訂正後は TU のみ）** | **174.6（65%）** | **170.8（66%）** | **119.9（89%）** |
| DistillCW（θ 0.9、変更前） | 167.8 | 168.0 | 101.5 |

（括弧内は現実的な上限に対する割合。誤ったコールの記録はすべて 0 件。）

Single で試して採らなかったルール（環境変数で有効にできます）：同じ周波数の前の回にも同じコールを読んだら信用する（`DISTILLCW_XROUND=C`、効果なし）、デコーダーが 2 語に分けたコールをつなぐ（`DISTILLCW_JOIN=1`、±0）、送信が続いているのに読めなくなった局には部分コールで返す（`DISTILLCW_OPEN_PARTIAL=1`、違うコールへの応答は 2 割減るが QSO/h は ±0）、オペレーターの反応を速くする（`DISTILLCW_LATENCY=0.7`、−5）。違うコールに応答した 382 件のうち、ITU で割り当てのないプリフィックスは 1.3%、短点・長点の区切りだけの誤りは 0.5% で、形の崩れた読みを削る・まとめる・分けることで正しいコールに戻せた例はありませんでした（形の崩れた読みは、もともと応答の候補になりません）。

デモのオペレーターは、どの局を取るかを自分では決めず、ピッカー（`demo::Picker`）の勧めに従います。ピッカーは受信した内容だけから判断する部品で、送信しない実運用のデコーダーでもそのまま使えます。ラウンド（呼ぶ局の一団）の始まりは、`--rounds tx` では自分の送信の終わり（デモだから分かる）、`--rounds gap:秒` では帯域全体で文字が出ない時間がその秒数続いたあとの最初の文字です。Pileup を 5 通りのシード（0〜4）で 10 分ずつ回した結果：tx 199 QSO/h・誤記録 0、gap:0.8 190・2、gap:1.2 199・1、gap:1.6 198・0（ラウンド数が送信回数とほぼ一致）。0.5 秒のように短いと呼ぶ局の途中でラウンドが切れて AGN? が増えます（シード 0 で 156 QSO/h）。Single はどの設定でも変わりません。`gap` の既定は 1.6 秒です。

```bash
cd apps/distillcw
cargo test --release -p distillcw-core         # Python 参照実装との一致（tests/data は scripts/make_distillcw_golden.py で作る）
cargo run --release -p distillcw-cli -- file.wav       # WAV をデコードしてチャネルごとに表示
cargo run --release -p distillcw-cli -- --demo 10 [--few] [--oracle] [--wpm 30] [--rounds tx|gap[:秒]] [--seed N] [--score] [--pitch real|legacy] [--span HZ] [--on-frac F] [--callers N]   # デモを画面なしで 10 分（--few は Single、--oracle は理想デコーダー、--rounds はピッカーのラウンドの区切り方、--score は受信内容を正解と照合、--pitch 以降は呼ぶ局のピッチの散らばりと同時に呼ぶ局数）
cd gui && npm install && npx tauri build             # インストーラ（Windows: NSIS、macOS: dmg）
```

`deepcw_gui/engine.py`・`audio.py` はアプリの Python 参照実装です（画面はありません）。`scripts/make_distillcw_golden.py` がこれと `scripts/stream_decode.py` から Rust のテスト用データを作ります。

## 構成

```
deepcw_distill/
  model.py      Conformer-CTC（教師と同じ構造、プリセット、局所アテンション、低ランク射影）
  svd_init.py   教師を切り詰めSVDで低ランク生徒に変換
  streaming.py  ストリーミング生徒のチャンク推論（固定形状ONNX書き出し）
  teacher.py    model.onnx → PyTorch
  features.py   参照実装と一致するGPUスペクトログラム
  synth.py      合成CW（ラベル付き）
  data.py       バッチ生成、実録音の切り出し、固定評価セット
  train.py      蒸留ループ（CTC+KL、AMP、EMA、評価、チェックポイント）
  export.py     ONNX書き出し＋int8量子化
  evaluate.py   ONNXモデルのSN比スイープ比較
  w1aw.py       ARRL W1AWコード練習の取得と、区間に切った評価セットの作成
  prosign.py    プロサイントークン（46 クラス）を 42 クラスへ戻す処理
  channel.py    スキマーのチャネル（周波数シフト、FIR）、速い AGC、伝搬
  pileup.py     パイルアップのシーン生成と評価（コールサインの正解率、誤ったコールサイン）
  qsosim.py     QSO シミュレータ（スキマーの前段、AFC、1 時間あたりの QSO 数）
scripts/
  setup.sh            deepcw-engine を third_party/ に取得
  verify_teacher.py   教師の再現を確認
  check_streaming.py  チャンク推論＝全系列推論の確認と速度測定
  stream_decode.py    ストリーミング推論の参照実装（numpy + onnxruntime、逐次STFT・逐次正規化・逐次CTC）
  eval_pileup.py      パイルアップのシーン別評価（FIR、周波数ずれ）
  eval_hallucination.py  雑音だけのときの出力と、確信度の高い文字の誤り率
  eval_latency.py     先読みの長さを制限したときの精度
  render_pileup.py    パイルアップの音声を WAV に書き出す（聞いて確かめる用）
  bn_recal.py         BatchNorm の統計値を取り直したときの比較
deepcw_gui/
  engine.py     スキマーの Python 参照実装（検出、AFC、チャネルごとのストリーミング推論）
  audio.py      WAV とサウンドカードの入力、3200 Hz への変換
apps/distillcw/
  core/         スキマーの本体（Rust）：リサンプラ、チャネルフィルタ、ストリーミング推論、検出と AFC、デモ
  cli/          distillcw-cli（WAV のデコード、画面なしのデモ）
  gui/          Tauri + Svelte の画面
  models/       埋め込むストリーミングモデル
```

## 既知の制約

- 評価は11.5秒の窓1回＋greedyデコードです。アプリのような窓のスライドと継ぎ合わせは含みません。
- 合成データだけでは、実際の手送りや混信への強さは測れません。段階4の実録音での確認が必要です。
  W1AWの評価セットは実際の送信の符号ですが、雑音は合成の白色雑音で、伝搬（QSB、混信）は含みません。
- `--attn-left/--attn-right` の局所アテンションは学習時のマスクだけです（キャッシュ推論はチャンク注意の `st*` のみ対応）。
- 長い連続音声でのストリーミングの評価は QSO シミュレータだけです。
- QSO シミュレータのプロトコルを実際の運用に合わせて直しました（呼ぶ局はほぼ 1 回だけ呼び、遅れて呼ぶ局はまれ。1 局でもコピーできたら即応答し、こちらが送信を始めると他局は止まる。交信の終わりは `TU`、自局のコールは 3〜5 交信ごと。テールエンダーは 3 割の確率で 1 局）。オペレータは、呼び出しが止んだ後は確定前の単語も読み、自局の送信が終わるとストリーミングデコーダーをリセットします。コールサインはプレフィックス＋数字＋サフィックスの形のものだけをコールとして扱います。10 分・シード 0 で、理想デコーダー 294、オリジナルの DeepCW（narrow スキマー）90、st96la_c 204 QSO/h（バストはいずれも 0）。これより前の QSO/h はすべて旧プロトコルの値で、直接は比べられません。
- 雑音の区間を挟む 36 秒のクリップ（`--long-frac`、`--long-dur`、CTC のみ）を 30% 混ぜて st96la_c から 4000 ステップ追加学習した st96la_l は、リセットなしで 24 → 72 QSO/h（リセットありは 114 QSO/h）。合成の CER は変わらず（強い信号 0%）。学習だけではまだリセットに届きません。
- 学習時に depthwise 畳み込みを「ずらして掛けて足す」形に書き換える高速化は、ROCm と `--compile` の組み合わせで勾配が NaN になるため、標準では無効です。2026-12-17 に `DEEPCW_FAST_CONV=1` に置き換えました（これも標準では無効。[rocm_speed_plan.md](rocm_speed_plan.md)）。
