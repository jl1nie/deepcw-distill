# DistillCW for the CoreS3: quick guide

[日本語](../ja/cores3_quick.md) · The full guide: [cores3.md](cores3.md)

DistillCW turns an M5Stack CoreS3 into a CW decoder for the IC-705: it receives the radio's
audio over Wi-Fi and shows the text of the station you tune in. It only listens.

## 1. Install (once)

1. Download `distillcw-cores3-<version>-full.bin` from the
   [release](https://github.com/jl1nie/deepcw-distill/releases/tag/cores3-v0.1.0).
2. Connect the CoreS3 to a PC by USB-C and open <https://espressif.github.io/esptool-js/> in
   Chrome or Edge.
3. **Connect** → choose the CoreS3's port → Flash Address `0x0`, the file → **Program**.
4. When it is done, press the CoreS3's reset button.

## 2. Set up (once)

**IC-705** (MENU → SET → WLAN Set): connect it to your Wi-Fi, note its IP address, and in
Remote Settings turn Network Control on and set a user and password.

**CoreS3**:

1. Tap **Setup** on the menu.
2. On your phone, join the Wi-Fi **DistillCW-setup** with the password on the screen.
3. Open **http://192.168.4.1** and enter: your Wi-Fi's name and password (2.4 GHz), the
   IC-705's IP address, and its network user and password.
4. **Save and restart**.

## 3. Use

Switch on: after 5 seconds the CoreS3 connects to the radio by itself.

| To | Do |
|---|---|
| Copy a station | Tune it to your CW pitch (zero beat), as by ear |
| Copy the next station | Tap the screen |
| Go back to the station at the pitch | Press for 1 second |
| Try it without a radio | Tap **Demo clips** on the menu |
| Change the settings | Press reset, tap **Setup** |

The text comes 1–2 seconds after the sound. Only one remote program can use the IC-705 at a
time: close RS-BA1 or wfview first.
