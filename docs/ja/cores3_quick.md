# CoreS3 版 DistillCW：簡単ガイド

[English](../en/cores3_quick.md)（この日本語版は 2026-12-18 の英語版に対応） · 詳しいガイド：[cores3.md](cores3.md)

DistillCW を入れると、M5Stack CoreS3 が IC-705 用の CW デコーダーになります。無線機の音声を Wi-Fi で受け取り、合わせた局の文字を画面に出します。受信するだけで、送信はしません。

## 1. インストール（最初に 1 回）

1. [リリース](https://github.com/jl1nie/deepcw-distill/releases/tag/cores3-v0.2.0)から `distillcw-cores3-<版>-full.bin` をダウンロードします。
2. CoreS3 を USB-C で PC につなぎ、Chrome か Edge で <https://espressif.github.io/esptool-js/> を開きます。
3. **Connect** を押して CoreS3 のポートを選び、Flash Address に `0x0` を入れてファイルを選び、**Program** を押します。
4. 終わったら CoreS3 のリセットボタンを押します。

## 2. 設定（最初に 1 回）

**IC-705**（MENU → SET → WLAN Set）：Wi-Fi につなぎ、IP アドレスを控えます。Remote Settings で Network Control を ON にし、ユーザーとパスワードを設定します。

**CoreS3**：

1. メニューの **Setup** をタップします。
2. スマホで、画面に出たパスワードを使って Wi-Fi の **DistillCW-setup** につなぎます。
3. **http://192.168.4.1** を開き、次の 5 つを入れます。
   - 自宅などの Wi-Fi の名前とパスワード（2.4 GHz）
   - IC-705 の IP アドレス
   - IC-705 のネットワークのユーザーとパスワード
4. **Save and restart** を押します。

## 3. 使い方

電源を入れて 5 秒たつと、CoreS3 は自分で無線機につなぎます。

| したいこと | 操作 |
|---|---|
| 局を受信する | 耳で聞くときと同じように、局を CW のピッチに合わせます（ゼロビート） |
| 次の局に移る | 画面をタップします |
| ピッチの局に戻る | 1 秒長押しします |
| 無線機なしで試す | メニューの **Demo clips** をタップします |
| 設定を変える | リセットを押して **Setup** をタップします |

文字は音から 1〜2 秒遅れて出ます。IC-705 を同時に使えるリモートのソフトは 1 つだけなので、RS-BA1 や wfview は先に終了してください。
