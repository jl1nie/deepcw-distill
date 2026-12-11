# deepcw-distill

[DeepCW](https://github.com/e04/web-deep-cw-decoder)（CW/モールス符号のConformer-CTCデコーダ、約361万パラメータ）を教師にして、
小さな生徒モデルへ知識蒸留するためのコードです。生徒は教師と**同じ入出力形式**（`spectrogram [B,1,T,65]` → `log_probs [B,T',42]`）なので、
書き出したONNXはdeepcw-engineのサンプルやWifi Rig CTRLにそのまま差し替えられます。

教師モデルは [e04/deepcw-engine](https://github.com/e04/deepcw-engine)（MIT License）のものを使います。このリポジトリには含めず、`scripts/setup.sh` で取得します。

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

- `--eval-w1aw` を付けると、評価のたびに `log.jsonl` に `w1aw_cer`（既定はSNR 99, −10, −13で256区間）と教師の値が加わります。`best.pt` の選択は今までどおり合成の評価セットで行います。
- MP3の読み込みには `soundfile`（requirements.txtに追加済み）を使います。ffmpegは不要です。

- 学習中は2000ステップごとに固定の評価セット（雑音なし、+30, +10, −10〜−16dB）でCERを測り、EMA重みの成績が最良のものを `best.pt` に保存します。ログは `runs/*/log.jsonl` です。
- ROCmで `--amp bf16` が不安定なら `--amp fp16` を試してください。`--compile` は任意です。
- 学習の速さは CPU側のデータ生成で決まることがあります。`it/s` が伸びない場合は `--workers` を増やしてください。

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
scripts/
  setup.sh            deepcw-engine を third_party/ に取得
  verify_teacher.py   教師の再現を確認
  check_streaming.py  チャンク推論＝全系列推論の確認と速度測定
  stream_decode.py    ストリーミング推論の参照実装（numpy + onnxruntime、逐次STFT・逐次正規化・逐次CTC）
```

## 既知の制約

- 評価は11.5秒の窓1回＋greedyデコードです。アプリのような窓のスライドと継ぎ合わせは含みません。
- 合成データだけでは、実際の手送りや混信への強さは測れません。段階4の実録音での確認が必要です。
  W1AWの評価セットは実際の送信の符号ですが、雑音は合成の白色雑音で、伝搬（QSB、混信）は含みません。
- `--attn-left/--attn-right` の局所アテンションは学習時のマスクだけです（キャッシュ推論はチャンク注意の `st*` のみ対応）。
- ストリーミング生徒の精度（チャンク長と誤り率の関係）は、まだGPUで学習して確かめていません。
