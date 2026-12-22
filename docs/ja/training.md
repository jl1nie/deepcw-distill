# モデルの学習

[English](../en/training.md) ・ この文書は英語版（原本）の翻訳です（2026-12-22 の版）。

モデルをさらに学習させたい人、別の構成を試したい人、今のモデルを再現したい人向けの説明です。今のモデルは、DistillCW のどのプログラムも使う H0b と、CoreS3 の S1b です。環境の準備、蒸留のしくみ、それらを作った手順（とその前の 0.1.0 のモデル st96la_c の手順）、学習のフラグ、モデルの評価のしかた、新しいモデルをプログラムに組み込む方法を扱います。

このプロジェクトでは、どの変更も次のルールで判断しています。**強い信号の誤りは 0 のままでなければなりません。** 実際の運用では、強い信号を読み違えると交信を 1 つ失ったり、誤ったコールで記録したりします。弱い信号は、もともと耳でも難しい信号です。モデルを採用するのは、強い信号の文字誤り率が 0 のままで、そのモデルを使うとアプリの 1 時間あたりの交信数が増えるときだけです（7 節）。

## 1. 準備

PyTorch が動く GPU が必要です。ここのモデルは AMD Radeon RX 7900 XTX と ROCm で学習しました。NVIDIA の GPU と CUDA でも同じように動きます（PyTorch ではどちらもデバイス名が `cuda` です）。

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/rocmX.Y   # CUDA 版でも可。pytorch.org を参照
pip install -r requirements.txt
bash scripts/setup.sh                 # e04/deepcw-engine（教師）を third_party/ に取得
python scripts/verify_teacher.py      # PyTorch 上の教師が ONNX Runtime と、どの SNR でも一致するか
```

`verify_teacher.py` は、argmax の一致 100%、最大誤差 1e-4〜1e-3 程度になるはずです。CPU で少しだけ回すと、学習の流れ全体を数分で確かめられます。

```bash
python -m deepcw_distill.train --preset st96 --device cpu --steps 30 --workers 0 --eval-every 30 --eval-clips 4 --out runs/smoke
```

なくても動くデータ：

- `JTDX_ALLCALL7=/path/to/ALLCALL7.TXT`：パイルアップの場面に実在のコールサインを使います（コールの 9 割）。JTDX に付属しているファイルです。
- W1AW の評価セット（ARRL のコード練習の実際の送信。7.2 節）。

## 2. しくみ

**教師。** DeepCW の `model.onnx` です（Conformer-CTC、360 万パラメータ、12 秒の窓全体を前後両方向に見る）。`teacher.py` が ONNX の重みを生徒と同じ PyTorch のクラスに読み込み、int8 の前段も再現して GPU で動かします。

**損失**（出力フレームごと）：

```
L = α · CTC(生徒, 正解ラベル) + (1 − α) · τ² · KL(教師_τ ‖ 生徒_τ)
```

生徒の出力の間隔は教師と同じ（30 ms に 1 フレーム）なので、フレームが 1 対 1 で対応します。因果的な生徒は、前後を見る教師より遅れて文字を出します。`--kd-delay D` を付けると、生徒のフレーム *t* を教師のフレーム *t* − *D* と比べます（ストリーミングの生徒では 4）。使った値は α = 0.5、τ = 2 です。

**データ。** クリップはすべて CPU のワーカーがその場で合成します（同じクリップは二度出ません）。スペクトログラムは GPU で計算し、DeepCW の前処理とビット単位で一致します。1 バッチは同じ長さ（4、8、12 秒のどれか）の 64 クリップです。

**評価とチェックポイント。** `--eval-every` ステップごとに EMA の重みを評価し（7.1 節）、`runs/<out>/log.jsonl` に書きます。その前に、EMA の重みのコピーを作り、続く `--bn-recal` 個の学習バッチで BatchNorm の統計を計り直します。重みと並べて平均した統計は、平均した重みに合いません。その統計のままだった S1 の追加学習では、間のあとの送信の最初の短い文字を落としていました（results.md）。評価し、保存するのはこのコピーです。`best.pt` は強い信号の評価で一番良かった EMA の重みです（`--select strong`）。`last.pt` は `--resume` 用に学習の状態全体を持ちます。`--keep-every N` で `stepN.pt` を残せます。

**ストリーミングの生徒**（`st*` のプリセット）は因果的です。前段は BatchNorm 付きの因果畳み込み、位置は RoPE、アテンションはチャンク単位（16 フレームのチャンクが、自分と直前 10 チャンク、つまり 4.8 秒を見る）、depthwise 畳み込みも因果的です。`la`（先読み）付きでは、最上位の層だけが次のチャンクも見ます。そのため計算はすべてチャンクごとに、状態を明示して行えます。`streaming.py` が、これを形の固定された ONNX として書き出します。

## 3. プリセット

| プリセット | 幅 | 層 | ヘッド | ストリーミング | パラメータ | 備考 |
|---|---|---|---|---|---|---|
| `teacher` | 192 | 6 | 6 | なし | 3,614,346 | DeepCW そのもの |
| `s128x6`、`s128x4`、`s96x6`、`s64x6` | 128〜64 | 6 / 4 | 4 | なし | 163 万〜42 万 | 全区間の生徒 |
| `svd16`〜`svd64` | 192 | 6 | 6 | なし | 72 万〜199 万 | 教師の射影をすべてランク R に切り詰め SVD で分解したもの |
| `st128`、`st96` | 128 / 96 | 6 | 4 | あり | 162 万 / 92 万 | チャンク 0.48 秒、過去 4.8 秒 |
| `st96la` | 96 | 6 | 4 | あり、1 チャンク先読み | 92 万 | st96la_c（0.1.0）はこのプリセット |
| **`st120la`** | 120 | 4 | 4 | あり、1 チャンク先読み | 96 万 | **H0b はこのプリセットに `--left-chunks 2`**（4.2 節） |
| **`st96x4`** | 96 | 4 | 4 | あり、1 チャンク先読み、過去 2 チャンク | 63 万 | **S1b（CoreS3）はこのプリセット**。線形層が `st120la` より約 36% 軽い |
| `st128la` | 128 | 6 | 4 | あり、1 チャンク先読み | 162 万 | 固定局（スキマー）向けに試した（`runs/st128la_fx`）。過去 10 チャンクでは送信の途中で語ごと落とし、採らなかった（[model_family_plan.md](model_family_plan.md)） |
| `st120c` | 120 | 4 | — | あり、1 チャンク先読み | 93 万 | `st120la` を `--left-chunks 2` にし、注意機構をなくしたもの。代わりに 2 つ目の畳み込みモジュール（因果的なカーネル 48 = 1.44 秒、最上層は 16 フレーム先も見る）で時間方向の情報を混ぜます（`mixer="conv"`）。注意機構の効果を確かめる比較用。S3 の交信の場面で注意機構より 1.3 ポイント悪く、CoreS3 でも速くなりませんでした（`docs/ja/wifi_eval.md`） |

幅と層は `--d-model`、`--layers`、`--heads` でも、チャンクは `--chunk` と `--left-chunks` でも指定できます。新しい構成は、普通は新しいクラスではなく、`model.py` の設定項目とプリセットとして加えてください。`--init` は、名前と形の合う重みをすべて写し、残りは新しく始めます（その数を表示します）。学習済みのモデルから別の構成を始められます。

**重なった文脈を、学習のクリップの中に収めてください。** 各層は、自分のチャンクとその前の `left_chunks` 個のチャンクを見ます。深さ方向の畳み込みが、さらに `conv_kernel` − 1 フレームを加えます。層を重ねると、出力は最大で `層の数 × ((left_chunks + 1) · chunk + conv_kernel − 1)` フレーム前までの音声に依存します。`st120la`（4 層、過去 10 チャンク）で 22.8 秒、6 層なら 34.2 秒です。学習のクリップは最長 12 秒で、どれも状態が 0 から始まるので、学習中はこの範囲にいつもクリップの始まりが入っています。12 秒を超えて流し続ける実際の音声では、始まりは一度も入りません。損失関数が何も縛っていない状態です。9 節の「雑音で因果的なモデルが止まる」の原因はこれです。`--left-chunks 2`（4 層で 7.4 秒）にし、クリップを 8 秒と 12 秒にすると、各クリップの後半で定常の状態を学習でき、無音のあとの初期化が要らなくなります（9 節）。連続したストリームで測ると、初期化なしの `s3L2` は、初期化ありの `st120la` より交信コーパスで 11 ポイント良く、複数の送信を含む長いクリップ（`--long-frac 0.3`）で、短い間のあとに残っていた欠けもなくなりました（model_family_plan.md の手順 2 と 4）。アプリと CoreS3 は、この値から初期化の要否を決めます（`needs_idle_reset`、`Config::idle_reset_s`）。

## 4. レシピ

### 4.1 st96la_c（DistillCW 0.1.0）

4 段階で、どの段階も前の段階の重みから始めます（`--init` は重みだけを引き継ぎ、最適化器は新しく作ります）。合計で約 22.5 万ステップです。

```bash
export JTDX_ALLCALL7=$HOME/src/WSJT-X/ALLCALL7.TXT
W1AW="--eval-w1aw data/w1aw/eval.npz"

# 1. ゼロからの基本の蒸留（15 万ステップ、約 4.8 時間）
python -m deepcw_distill.train --preset st96 --out runs/st96 --alpha 0.5 --kd-delay 4 $W1AW

# 2. 雑音の基準の揺らし、短めの語間、連結プロサイン、カットナンバー（4 万）
AUG="--farnsworth 0.05 1.8 --norm-causal 0.3 --norm-jitter-p 0.5 --norm-jitter 1.0 --teacher-amp --compile $W1AW"
python -m deepcw_distill.train --preset st96 --out runs/st96n --init runs/st96/best.pt \
  --alpha 0.5 --kd-delay 4 --lr 5e-4 --steps 40000 $AUG

# 3. 1 チャンクの先読み + プロサイントークン（2 万。1 万ステップ時点を採用）
python -m deepcw_distill.train --preset st96la --prosign-tokens --out runs/ab_st96la --init runs/st96n/best.pt \
  --alpha 0.5 --kd-delay 4 --lr 3e-4 --warmup 500 --steps 20000 --seed 11 --keep-every 5000 $AUG

# 4. スキマーのチャネル（AFC + FIR）とパイルアップの場面（2.5 万）
python -m deepcw_distill.train --preset st96la --prosign-tokens --out runs/st96la_c --init runs/ab_st96la/step10000.pt \
  --alpha 0.5 --kd-delay 4 --lr 3e-4 --steps 25000 --pileup-frac 0.15 --channel-synth 0.5 --channel-err 22 \
  --ctc-gate 0.3 --ctc-gate-scope pileup --eval-pileup 48 --seed 13 $AUG
```

各段階を入れた理由と、試して採らなかった案は [notes.md](notes.md) と `docs/training_plan.md`（当時の記録。results.md より前）にあります。st96la_c には無音のあとの初期化が要ります（9 節）。今のモデルには要りません。

### 4.2 H0b と S1b：今のモデルの作り方

H0b は 0.2.0 から DistillCW のすべてのプログラム（アプリ、Web 版、スキマー、C API、CLI）が使うモデルです。`models/s3/h0/h0.dcwt` を int8 で動かし、ONNX 版は `apps/distillcw/models/model_stream.onnx` です。S1b は CoreS3 のモデル（`models/s3/s1b`）です。どちらも 1 つのレシピから大きさ違いで作りました（[model_family_plan.md](model_family_plan.md)）。`models/s3/` の各フォルダーに、チェックポイントと、実際のコマンドを書いた `cmd.sh` があります。

```
DeepCW の教師（3.6 M）
 ├─ st120la をいちから 15 万ステップ、--mid-start 0.3（ms150k）
 │   └─ CoreS3 の場面の配分（--scene-mix s3）で 6 万ステップ（st120la_s3、過去 6 チャンク）
 │       └─ 過去 2 チャンクにして 5 万ステップ（s3L2、best.pt はステップ 1.4 万）   models/s3/s3L2
 │           └─ 長いクリップで 1 万ステップ（H0、ステップ 6 千）                      models/s3/h0
 │               └─ 長いクリップにキャリアを入れて 4 千ステップ
 │                   └─ 長いクリップにフェージングと flutter を入れて 4 千ステップ = H0b（アプリ）
 └─ st96x4 を場面の配分でいちから 15 万ステップ（s3d96、ステップ 11 万）          models/s3/s3d96
     └─ 長いクリップで 1 万ステップ（ステップ 1 万）、キャリアで 4 千ステップ = S1    models/s3/s1
         └─ フェージングと flutter で 4 千ステップ（S1 の B）
             └─ BatchNorm の統計を EMA の重みに合わせて推定し直す = S1b（CoreS3）
                                                                                  models/s3/s1b
```

各段階で何を直したか、何を測って決めたか（文字誤り率は [wifi_eval.md](wifi_eval.md) の模擬コーパスを、実機と同じ前段と int8 の経路でデコードしたもの。対にした差と 95% 区間はリンク先にあります）：

| 段階 | 直したこと | 決め手 |
|---|---|---|
| `--mid-start 0.3`（ms150k） | 送信の途中から読み始めること（ダイヤルを回して局に合わせたとき） | ダイヤル操作の場面 27.7 → 10.2%、スイープ 13.4 → 6.0%（当時のアプリのモデルと比べて。[wifi_eval.md](wifi_eval.md)、2026-12-15） |
| 場面の配分 `s3` | 目的の局は 1 つで、ピッチ近くのいちばん強い局。CoreS3 と Single モードの仕事 | 同じコーパスを実機の前段で（wifi_eval.md） |
| 過去 2 チャンク（文脈 7.4 秒） | 文脈が 12 秒の学習クリップより長いと、因果的なモデルは雑音が数秒続いたあとデコードしなくなります。2 チャンクならそうならず、無音のあとの初期化も要りません | 交信コーパスで 29.9 → 18.6%（初期化ありのアプリの `st120la` と比べて。[model_family_plan.md](model_family_plan.md) の手順 2、この文書の 3 節と 9 節） |
| 長いクリップ（`--long-frac 0.3 --long-dur 36`） | 前の送信から数秒で始まった送信の頭が落ちること | 強い信号の誤り 248 → 4（H0）、331 → 7（S1）。交信と CQ は ±1 ポイント以内（model_family_plan.md の手順 4） |
| キャリア（`--long-carrier 0.5`） | チューニングのキャリアを `0` と読むこと | 1 時間のキャリアから読んだ文字数：2 つのコーパスで 32 → 0 と 20 → 2（s3L2 → H0）、32 → 4 と 22 → 0（s3d96 → S1）（[results.md](results.md) のデコード精度） |
| フェージングと flutter（`--long-fading 0.5 --long-flutter 0.1`） | 弱い信号を落とす原因は SNR ではなくフェージングでした。H0 は −8 dB でもフェージングなしなら 0.6%、poor のフェージングで 24%、flutter で 64% | −8 dB の flutter で 64 → 40%（H0）、63 → 37%（S1）。ほかのフェージング、QRN、強い信号は変わらず。デモは 180.6 交信/時（前は 178.2）（results.md の「Flutter, A/B」） |
| BatchNorm の統計の推定し直し（`scripts/bn_recal.py`、今は `train.py --bn-recal`） | S1 の B が送信の最初の 1 文字を落とすこと（`R R` を `R` と読む）。EMA の重みと一緒に保存した統計が、生の重みのものだったため | 確率 0.9 未満で読んだ最初の文字 9.5 → 5.3%、強い信号の文字誤り 85 → 40（S1 は 48）、−8 dB の flutter 70.9%（S1）→ 33.9%（[results.md](results.md) の「S1's lost first letters」） |

どちらの機器のモデルも、精度と同じくらい速さで選んでいます。H0b は CoreS3 でも動き、CQ のコーパスでの精度は同じです（14.1% 対 14.2%）。ただ、1 ステップが S1 の 251 ms に対して 312 ms かかり、20 分のうち文字が 0.8 秒以上遅れた時間が 83 秒に対して 136 秒でした（results.md の「H0b on the board」）。デスクトップには余裕があるので、アプリは幅の広いモデルを使います。

### 4.3 試して採らなかったもの

| 試したこと | 結果 | 記録 |
|---|---|---|
| 過去 2 チャンクではなく 10 や 3 チャンク | 無音のあとの初期化があるときだけ良い。初期化なしではスイープで 18.0 / 7.9%（2 チャンクは 4.1%） | 9 節、wifi_eval.md |
| 文脈の長さだけを変える比較（計画の手順 3） | 不要。2 チャンクがすでに 11 ポイント勝っていた | model_family_plan.md の手順 2 |
| `st120c`（注意機構なし、2 つ目の畳み込みで代用） | 交信で 1.3 ポイント悪く、CoreS3 でも速くならない | 3 節 |
| `s3d96` を新しい場面で 5 万ステップ追加学習 | CQ でも交信でも改善なし | `models/s3/README.md` |
| 雑音の区間を挟む長いクリップ（過去 2 チャンクにする前） | 雑音のあとの停止は直らず、パイルアップで強い信号が悪化 | 9 節 |
| 長いクリップで語を 2 回送る（`--long-repeat`） | `R R` を `R` と読む対策のつもりだったが、原因は別（BatchNorm）だった | results.md の「S1 with fading」 |
| 最初の文字が聞き取れない長いクリップで CTC を外す（`--long-judge`） | 最初の文字は変わらず（9.4% 対 9.5%）。オプションは削除 | results.md の「S1's lost first letters」 |
| S1 の形を H0b から蒸留（`--teacher`、`--kd-long`） | 交信のコーパスでは良いが、強い信号でコールの読み違いが増える（15 対 8） | results.md の「H0b on the board」 |
| CoreS3 で H0b を使う | 精度は同じで、遅れが大きい | 上の段落 |
| H0b の BatchNorm の統計の推定し直し | 変化なし（H0b はもともと最初の文字をほとんど落とさない）。差し替えず | results.md |
| デスクトップ向けにもっと幅の広いモデル | 作らず。幅 96 と 120 で同じ成績だった | model_family_plan.md の手順 4 |

## 5. 学習データ

| 種類 | フラグ | 中身 |
|---|---|---|
| 合成 CW | 常に | 12〜40 wpm、長点比 2.6〜3.6、手送りのばらつき、立ち上がり 2〜8 ms、ピッチ 450〜1150 Hz とドリフト、QSB、インパルス雑音（QRN）、6 dB 以上弱い混信局 1 局（QRM）、信号なしのクリップ（3%）。SNR は −18〜−6 dB が 60%、−6〜+10 dB が 30%、+10〜+40 dB が 8%、雑音なしが 2%。本文はコールサイン、運用の語、数字、ランダムな文字列 |
| パイルアップの場面 | `--pileup-frac P` | CQ のあとの呼び出しと交信のやり取り。局ごとにピッチ、タイミング、速度、キーイング、レベル、フェージング（Watterson）が違い、目的局 1 局にだけ正解ラベルが付きます。教師には同じ雑音の中の**目的局だけ**を聞かせる（特権情報による蒸留）ので、生徒は目的局を聞き分けることを覚えます |
| ゼロビートのパイルアップ | `--zerobeat-frac P`（パイルアップの場面に対する割合） | ほとんどの局が DX の周波数で呼びます。ほかの局が目的局と 10 Hz・3 dB 以内で重なるクリップ（`pileup.MASK_HZ`、`MASK_DB`）には印を付けます。耳でもモデルでも区別できないためです。`--zb-no-kd` では、そのクリップで KL の項を使いません |
| スキマーのチャネル | `--channel-synth P` | 普通のクリップの割合 P を、アプリのチャネルに通します。800 Hz へ移し、`--channel-bw` の幅（40〜100 Hz）の FIR を通し、同調のずれは `--channel-err` に従います |
| CoreS3 の場面 | `--scene-mix s3`（`--pileup-frac` と一緒に使う） | スキマー向けの配分（`pileup.SCENES`。4 割が 3〜10 局の密なパイルアップ）の代わりに、SOTA/POTA のアクティベーションの場面（`pileup.SCENES_S3`）を使います。6 割は、自分の CQ に呼んでくる局です。1〜3 局（50/30/20%）で、7 割が自局のピッチから 30 Hz 以内、全員が 100 Hz 以内にいて、クリップの 0.3〜1.5 秒後に呼び始めます。最も強い局が目的局です（こちらはその局に応答します）。同じチャネルに入る局は 6 dB 以上弱くし、ほかに 0〜2 局が 150〜600 Hz 離れたところで呼びます。2 割 8 分は交信、1 割 2 分はチャネルに誰もいない場面です。どの場面でも、呼ぶ局はコールを 1 回だけ送ります（85%。2 回が 7%、`DE` を付けるのが 8%）。POTA の CW ガイドとパイルアップの作法に合わせたもので、2026-12-16 までは 4 割が 2 回送っていました |
| 長いクリップ | `--long-frac P --long-dur S` | 送信の間に雑音だけの区間を挟んだ S 秒のクリップ |
| その中のキャリア | `--long-carrier P` | 3 秒以上の雑音の区間に、打鍵していないキャリアを入れる確率。ラベルは「何もない」（H0 と S1 は 0.5） |
| その中のフェージング | `--long-fading P` | 送信に Watterson のフェージング（CCIR の good、moderate、poor）をかける確率。長いクリップは CTC だけで学習するので、フェージングに弱い教師モデルの読みは教えません（H0 は 0.5） |
| flutter | `--long-flutter F` | フェージングをかける送信のうち、オーロラの flutter（ドップラー広がり 10 Hz）にする割合（H0 は 0.1） |
| 2 回送る語 | `--long-repeat P` | 語を 2 回送る確率（R R、5NN 5NN、コールサインを 2 回）。半分は短い語を繰り返します（S1 で 0.3 を試しました） |
| 実際の録音 | `--real-dir DIR --real-frac P` | ラベルのない `.wav`。KL の項だけで学習します |

スペクトログラムの正規化は、生徒の側だけ揺らします（`--norm-causal`、`--norm-jitter-p`、`--norm-jitter`）。雑音の基準が 1 つに決まっていることに頼らないようにするためです。リアルタイムのデコードでは過去 6 秒から雑音を推定しますが、学習の既定ではクリップ全体から推定します。

## 6. フラグ

すべてのフラグは `python -m deepcw_distill.train --help` で見られます。主なものは次のとおりです。

**モデル**

| フラグ | 既定 | 意味 |
|---|---|---|
| `--preset` | `s128x6` | 3 節 |
| `--prosign-tokens` | なし | BK、KN、AR、SK にそれぞれ 1 クラスを割り当てます（46 クラス）。書き出しのときに 42 クラスへ戻します |
| `--chunk`、`--left-chunks` | プリセットの値 | ストリーミングのチャンク（30 ms のフレーム数）と、見る過去のチャンク数 |
| `--attn-left`、`--attn-right` | なし | 全区間の生徒の局所アテンション（学習時のマスクだけで、キャッシュを使う推論はありません） |

**最適化**

| フラグ | 既定 | 意味 |
|---|---|---|
| `--steps`、`--batch` | 150000、64 | |
| `--durations` | `4,8,12` | クリップの長さ（秒）。バッチごとに 1 つを順に使います（過去 2 チャンクのモデルでは `8,12,12`。クリップの後半で定常の状態を学習させるため。3 節） |
| `--lr`、`--warmup`、`--weight-decay` | 1.5e-3、3000、0.01 | 線形のウォームアップのあと、`--lr` の 5% までコサインで下げます。学習済みの重みから続けるときは 3e-4〜5e-4 |
| `--alpha`、`--tau` | 0.3、2 | CTC の重みと KL の温度（ストリーミングのモデルはすべて 0.5） |
| `--kd-delay` | 0 | 生徒が教師より遅れてよいフレーム数（ストリーミングでは 4） |
| `--teacher` | DeepCW の `model.onnx` | 先生。DeepCW の ONNX か、こちらのチェックポイント（`.pt`、例：`models/s3/h0/best.pt`。重みは固定し、クリップ全体を読む。46 クラスなら略符号のトークンもそのまま教える） |
| `--kd-long` | なし | KL の項を長いクリップにもかける（`.pt` の先生が必要。DeepCW の 12 秒の窓では読めない） |
| `--blank-weight` | 1.0 | 教師がほぼ確実に空白記号（blank）とするフレームの KL を軽くします |
| `--kd-max-snr` | なし | この SNR を超えるクリップでは CTC だけで学習します |
| `--peak-floor` | 1e-3 | 雑音の下限を、クリップのピークに対する比で抑えます（参照の前処理と同じ。変えないでください） |
| `--ctc-gate G`、`--ctc-gate-scope` | なし、`pileup` | 目的局だけを聞いた教師の文字誤り率が G（0.3 = 30%）を超えるクリップでは、CTC の項を使いません。そこではラベルが読めないので、推測させる代わりに、KL の項で「自信がない」ことを教えます |
| `--init` / `--resume` | | 重みから始めて最適化器は新しく作る / `last.pt` から学習を続ける |
| `--amp`、`--teacher-amp`、`--compile` | bf16、なし、なし | 生徒・教師の混合精度、`torch.compile` |
| `--compile-teacher`、`--compile-mode`、`--fused-adam`、`--compile-loss` | なし、default、なし、なし | 教師も compile する、`reduce-overhead` で CUDA Graphs、AdamW の fused カーネル（有限でないステップの判定も GPU 上で行う）、特徴量と KL も compile する（効果は測れず）。CUDA での高速化は 9 節 |
| `--mid-start P` | 0 | 合成クリップのうち、送信の途中（0.3〜4 秒）から始まるものの割合（途中で切れた語はラベルに入れない） |
| `--scene-mix` | `skimmer` | `--pileup-frac` で使う運用の場面：`skimmer`（密なパイルアップ）か `s3`（CoreS3 の場面、5 節） |
| `--channel-bp` | 0.8 | パイルアップのクリップのうち、スキマーのチャネル（40〜100 Hz、局を 800 Hz に置く）を通して見せる割合。残りは約 500 Hz の無線機のフィルターを通す（H0 と S1 は 1.0） |
| `--channel-bw LO HI` | 40 100 | チャネルの見え方の幅の範囲（Hz）。`--channel-synth` と場面のクリップに使います（CoreS3 は 50 Hz。S3 用の学習では 40 70） |
| `--ema` | 0.999 | 重みの EMA（評価と書き出しに使うのはこちら） |
| `--time-parts N`、`--profile N` | なし | N ステップを、ステップの部分ごとに計時する（CPU の時間と、CUDA イベントによる GPU の時間）／`torch.profiler` で N ステップをプロファイルする（`<out>/profile.txt`、`trace.json`）。どちらも結果を表示して終了する。ROCm の計画（[rocm_speed_plan.md](rocm_speed_plan.md)）で使用 |
| `--workers` | 8 | データを作るプロセスの数。it/s が CPU で頭打ちなら増やします |
| `--seed` | 0 | |

**評価とチェックポイント**

| フラグ | 既定 | 意味 |
|---|---|---|
| `--eval-every`、`--eval-clips`、`--eval-snrs` | 2000、64、`99,30,10,-10,-12,-14,-15,-16` | 合成の評価（99 は雑音なし） |
| `--bn-recal N` | 100 | 評価の前に、EMA の重みのコピーの BatchNorm の統計を N 個の学習バッチで計り直す。評価し、`best.pt` と `stepN.pt` に書くのはこのコピー（`last.pt` は平均のまま）。0 で使わない |
| `--eval-strong-clips` | 300 | 強い信号の評価セットの大きさ |
| `--eval-w1aw`、`--eval-w1aw-snrs`、`--eval-w1aw-clips`、`--eval-w1aw-min-wpm` | なし、`99,-10,-13`、256、12 | W1AW の実際の送信のセット（7.2 節） |
| `--eval-pileup N` | 0 | 場面の種類ごとに N 個のパイルアップの場面を、目的局のコールで採点します |
| `--select` | `strong` | `best.pt` を強い信号の評価で選びます。全体の CER は、ほぼ同点のときの判定にだけ使います |
| `--clean-max` | 0.3 | `--select strong` のとき、強い信号の CER（合成の 10 dB 以上と W1AW の雑音なし）がこの % を超えるチェックポイントは、これを下回るものが 1 つもないときだけ選ばれます |
| `--keep-every` | 10000 | N ステップごとに `stepN.pt` を残します |

## 7. モデルの評価

### 7.1 学習中

評価のたびに `log.jsonl` に 1 行加わります。

| 項目 | 中身 |
|---|---|
| `student_cer` | 固定の合成評価セットでの、SNR ごとの文字誤り率（%） |
| `strong_cer`、`prosign_cer`、`fast_cer` | 強い信号の評価セット：+20 dB（300 クリップ）、連結プロサイン、雑音なしの 35〜40 wpm。**0 でなければなりません** |
| `*_teacher_cer` | 同じセットでの教師の値 |
| `w1aw_cer` | W1AW の実際の送信。雑音なしと、雑音を加えたもの |
| `pileup` | 場面の種類ごとの、目的局のコールを正しく読めた割合（`call`）、誤ったコール、CER |

### 7.2 W1AW の評価セット

ARRL の W1AW コード練習のアーカイブから、10〜40 wpm の実際の機械送信の符号を、11.5 秒以下の区間と本文の組に切り出したものです。音声の権利は ARRL にあるので、`data/`（git の対象外）に置き、配布しないでください。

```bash
python -m deepcw_distill.w1aw fetch --out data/w1aw/raw --per-speed 2
python -m deepcw_distill.w1aw build --raw data/w1aw/raw --out data/w1aw/eval.npz --device cuda
```

### 7.3 学習のあと：ONNX と場面ごとの評価

```bash
python -m deepcw_distill.export runs/X/best.pt --out export/X.onnx      # st* のプリセットでは export/X_stream.onnx も書き出す
python -m deepcw_distill.evaluate third_party/deepcw-engine/model.onnx export/X.onnx --w1aw data/w1aw/eval.npz
python scripts/eval_pileup.py --clips 96 --model third_party/deepcw-engine/model.onnx --model export/X.onnx
python scripts/stream_decode.py export/X_stream.onnx --synthetic 80 --snr -12     # ストリーミングの経路全体
python scripts/export_tiny.py runs/X/best.pt --out export/X.dcwt                 # プログラムが動かす形（BN を畳み込む）
```

Rust のプログラムは、CoreS3 と同じく `.dcwt` を int8 で動かします。int8 でも float32 と同じように読めるかを確かめてください（`distillcw-cli file.wav --model export/X.dcwt` を `--float` ありとなしで）。CoreS3 用のモデルは、模擬交信と CQ のコーパスを、実機と同じフロントエンドで採点します（`scripts/decode_parallel.py`、`scripts/compare_models.py`。コマンドは `models/s3/README.md` にあります）。

### 7.4 最後の判断：アプリのデモでの 1 時間あたりの交信数

クリップごとの誤り率では見えないことがあります。連続した音声での振る舞い、語の切れ目のタイミング、ピッカーが確信度をどう使うかは、アプリ全体を動かして初めて分かります。`distillcw-cli --demo` は、デコーダーがコピーした文字だけで 10 分間の仮想パイルアップを運用します。モデルは組み込みの H0b で、`--model` で別の `.dcwt` を指定できます。次のスクリプトは、それを多くのシードで並列に動かし、結果を保存しておきます。

```bash
cd apps/distillcw && cargo build --release -p distillcw-cli && cd ../..
M=$PWD/export/X.dcwt
python scripts/distillcw_demo_matrix.py --callers 10 3 --seeds 30 \
  --set base="--reliable-first --no-twice" --set new="--reliable-first --no-twice --model $M"
python scripts/distillcw_demo_matrix.py --callers 3 --seeds 60 \
  --set Sbase="--reliable-first --no-twice --few" --set Snew="--reliable-first --no-twice --few --model $M"
```

出力には、1 時間あたりの交信数（QSO/h）、誤ったコールで記録した交信（busted）、訂正の回数、AGN? の回数が出ます。Single モードは、30 シードの組ごとに ±5 QSO/h ほどばらつくので、60 シードを使ってください。モデルを採用するのは、強い信号の CER が 0 のまま、誤ったコールの記録がなく、QSO/h が上がるときです。`--oracle` を付けると上限（完全なデコーダー）が分かります。（ONNX のモデルは `--features ort` でビルドした CLI で動きます。）

コンテストの S&P では最後の文字の遅れが効くので、`cargo run --release -p distillcw-core --example sp_run -- 30 6`（30 分 × 6 シード）も動かします。これは H0b を組み込んでいるので、別のモデルを試すには `core/examples/sp_run.rs` のパスを変えます。スキマーは、ALL JA の合成バンド（`skim/examples/allja_iq` で作るファイルを `distillcw-skim --iq` で読み、正解のファイルと照合する）でスポットを比べます（[results.md](results.md) の「バンド全体を受けるコンテスト用スキマー」）。

## 8. プログラムへの組み込み

どのプログラムも `models/s3/h0/h0.dcwt` からモデルを組み込んでいます（`apps/distillcw/gui/src-tauri/src/main.rs`、`web/src/lib.rs`、`skim/src/main.rs`、`capi/src/lib.rs` の `include_bytes!`、`cli/src/main.rs` の既定値、core の例とテスト）。新しいモデルを採るには：

```bash
mkdir models/s3/X && cp runs/X/best.pt runs/X/last.pt models/s3/X/       # チェックポイントと、コマンドを書いた cmd.sh を残す
python scripts/export_tiny.py runs/X/best.pt --out models/s3/X/X.dcwt
python -m deepcw_distill.export runs/X/best.pt --out models/s3/X/X.onnx  # X_stream.onnx(.json) も書き出す
python scripts/check_streaming.py --checkpoint runs/X/best.pt           # チャンク推論 == 全系列推論（約 1e-6、argmax 100%）
cp models/s3/X/X_stream.onnx      apps/distillcw/models/model_stream.onnx
cp models/s3/X/X_stream.onnx.json apps/distillcw/models/model_stream.onnx.json
.venv-gui/bin/python scripts/make_distillcw_golden.py                  # Python の参照実装から Rust のテストデータを作る
grep -rl 'models/s3/h0/h0.dcwt' apps/distillcw --include=*.rs           # これらを models/s3/X/X.dcwt に向ける
cd apps/distillcw && cargo test --release -p distillcw-core
cd ../../embedded && cargo test                                         # distillcw-tiny を ONNX Runtime と比べる
```

`model_stream.onnx` は `scripts/stream_decode.py` とゴールデンテストが使い、リリースに添える ONNX にもなります。`.venv-gui` は torch を入れない小さな環境です（numpy、onnxruntime、soundfile）。CoreS3 のファームウェアは、ビルドのときに `DISTILLCW_BLOB` で指定した `.dcwt` を組み込みます（`embedded/cores3/build.rs`。S1b は `models/s3/s1b/s1b.dcwt`）。

## 9. はまりどころ

- **強い信号の誤りの床。** −15 dB で良くなる一方で、強い信号に 0.1〜0.4% の誤り（多くは送信の最初で 2 語がつながる誤り）が出ることがあります。平均の CER ではなく、必ず `strong_cer` と W1AW の雑音なしを見てください。
- **雑音で因果的なモデルが止まる。** 雑音だけが数秒続くとデコードしなくなります。全区間の推論でも同じです。クリップごとの評価では見えません。過去 10 チャンクのモデル（st96la_c）では、文字が出ないまま 4 秒たったらデコーダーを初期化して対処します（[model.md](model.md) の 4 節）。過去 2 チャンクの今のモデルには要りません。雑音の区間を挟む長いクリップで学習しても（`--long-frac`）なくならず、パイルアップでの強い信号が悪くなりました。原因は、重なった文脈が学習のクリップより長いことです（3 節）。S3 用モデルを、8 秒と 12 秒のクリップで、過去 10・3・2 チャンクにして 5 万ステップ学習し直しました（2026-12-16、CoreS3 と同じ経路で採点、`docs/ja/wifi_eval.md`）。スイープの誤り率は、初期化なしで 18.0 / 7.9 / 4.1%、初期化ありで 3.1 / 4.4 / 4.0% でした。S3 の交信を模した 100 場面では、初期化を切ると、過去 10 チャンクで +2.9 ポイント、2 チャンクで +0.2 ポイントでした。2 チャンクのモデルは全体の精度が同じで（交信の場面で 21.0% 対 21.2%）、18 WPM 未満だけ少し悪くなります。
- **ROCm での `--compile`** は、`st120la` で損失が有限でなくなりました。付けずに学習してください。
- **ROCm での速さ**（RX 7900 XTX、st96x4、2026-12-17）。`--teacher-amp --compile --compile-teacher --fused-adam` で毎秒 14.3 ステップです。`reduce-overhead`（HIP Graphs）は ROCm では遅くなります（10.7）。MIOpen の小さい畳み込みを書き換える高速化（`DEEPCW_FAST_CONV=1`、標準では無効）は、ステップでは速くなりませんでした。[rocm_speed_plan.md](rocm_speed_plan.md) を参照してください。
- **ファーンズワース方式の間隔**は、文字間と語間の区別をあいまいにします。20% の割合で最大 2.5 倍にしたときは語がつながるようになったので、今は 5% で最大 1.8 倍にしています。
- **生徒に聞こえる重なりが、教師には聞こえない。** パイルアップの場面では、教師は目的局だけを聞きます。2 局が原理的に区別できないところでは、教師の出力を真似させることは不可能を求めることになります。`--zb-no-kd` と 10 Hz・3 dB の印はそのためのものです。
- **学習の速さ**は、CPU でのデータ生成で決まることがよくあります。it/s を見て、`--workers` を増やしてください。チャネルの見え方の FIR を FFT で計算し、キーイングの包絡線を単語単位で作るようにしました（2026-12-15）。S3 の配分のバッチ 1 つを 1 プロセスで作る時間が 2.06 秒から 0.80 秒になり、作られるクリップは同じです（乱数を引く順も同じで、音声の差は 1e-11 以内）。
- **CUDA での速さ**（RTX 4060、st120la、2026-12-14）。モデルが小さいので、1 ステップの時間を決めるのはメモリ帯域ではなく、カーネルの起動と、CPU が GPU を待つ時間です（7900 XTX でも帯域は効きませんでした）。毎秒ステップ数は、標準設定 6.5、`--teacher-amp` 7.6、`--compile` 10.0、EMA の更新を `_foreach` でまとめて 10.7、`--compile-teacher` 12.7、`--fused-adam` 13.0、`--compile-mode reduce-overhead`（CUDA Graphs）14.0、毎ステップの GPU 待ちをなくして（長さと添字は CPU に置き、有限でないステップの扱いは fused AdamW の `found_inf` で行う）15.0 です。`--compile-loss` とワーカーを増やすことは効きませんでした。600 ステップ目の損失は 4 桁まで同じで、ゼロから 5,000 ステップ回して有限でないステップは出ていません。`--workers 8 --teacher-amp --compile --compile-teacher --fused-adam --compile-mode reduce-overhead` を使ってください。

## 10. 新しいモデルを提案するとき

次の 4 つの数字をそろえてください。強い信号の CER（0 であること）、W1AW の雑音なしと −10 dB、合成の −12 / −15 dB の CER、デモの QSO/h（Pileup の 10 局と 3 局は 30 シード、Single は 60 シード）です。QSO/h は、同じ実行ファイルで動かした H0b と比べます。CoreS3 用のモデルは、交信と CQ のコーパスで、実機と同じフロントエンドの S1b と比べます。結果と、これまでに試したことの経緯は [results.md](results.md) にまとめます。
