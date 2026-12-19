# DistillCW on the M5Stack CoreS3: installation and use

[日本語](../ja/cores3.md) · One page: [the quick guide](cores3_quick.md)

The CoreS3 decoder copies the one station tuned on an IC-705 and shows the text on the
CoreS3's screen, with no PC. The CoreS3 takes the radio's receive audio over Wi-Fi (the
IC-705's network remote) and only listens: it does not key the transmitter or change the
radio's settings. A demo mode decodes clips built into the firmware, with no radio.

This is a preview (December 2026). The design and measurements are in
[esp32.md](esp32.md).

## 1. What you need

- An **M5Stack CoreS3** (ESP32-S3, 16 MB flash, 8 MB PSRAM). Other M5Stack models do not run
  this firmware.
- A USB-C cable that carries data (not a charging-only cable).
- A PC with Chrome or Edge (for writing the firmware from the browser), or Python
  (`esptool`) or Rust (`espflash`) for the command line.
- An **IC-705** and a Wi-Fi network (an access point or router) that both the IC-705 and the
  CoreS3 can join. The CoreS3 joins 2.4 GHz networks only.

## 2. Download

From the [CoreS3 firmware release](https://github.com/jl1nie/deepcw-distill/releases/tag/cores3-v0.2.0):

| File | Write at | Use it for |
|---|---|---|
| `distillcw-cores3-<version>-full.bin` | `0x0` | **First install.** Bootloader, partition table and app in one image. Clears the saved settings (Wi-Fi, radio): run Setup again afterwards |
| `distillcw-cores3-<version>-update.bin` | `0x10000` | **Updating** a CoreS3 that already runs DistillCW. Writes the app only and keeps the settings |

Writing an image at the wrong address leaves a CoreS3 that does not start; writing the right
one again fixes it.

## 3. Write the firmware

Connect the CoreS3 to the PC with the USB-C cable. No driver is needed on Windows 10 and 11,
macOS or Linux: the CoreS3's USB port is the ESP32-S3's own.

### From the browser (Chrome or Edge)

1. Open Espressif's web flasher, <https://espressif.github.io/esptool-js/>.
2. Leave the baud rate at its default and press **Connect**. Choose the CoreS3's port in the
   list (on Windows a COM port, "USB JTAG/serial debug unit"; on macOS `cu.usbmodem…`).
3. Under **Program**, set **Flash Address** to `0x0` and choose
   `distillcw-cores3-<version>-full.bin` (for an update: `0x10000` and the `update` file).
4. Press **Program** and wait until it reports that it is done (about a minute).
5. Press the CoreS3's reset button once (the small button on its side).

### From the command line

With Python's esptool (`pip install esptool`):

```bash
esptool.py --chip esp32s3 write_flash 0x0 distillcw-cores3-<version>-full.bin
```

With espflash (`cargo install espflash`):

```bash
espflash write-bin 0x0 distillcw-cores3-<version>-full.bin
```

For an update, write the `update` file at `0x10000` in place of `full` at `0x0`. Both tools find
the port by themselves; add `-p <port>` (`--port` for esptool) if there are several.

### If the PC cannot connect

Put the CoreS3 into download mode: hold its reset button for about 3 seconds, until the green
LED inside lights, then let go. Write the firmware, then press reset once to start it.

## 4. First start

After a few seconds the CoreS3 shows a menu with three lines. Tap a line to choose:

| Line | What it does |
|---|---|
| IC-705 over Wi-Fi | Decodes the IC-705 (shows "needs Setup" until the settings are saved) |
| Demo clips | Decodes the clips built into the firmware: try this first to see that it works |
| Setup (Wi-Fi, radio) | Enters the Wi-Fi network and the IC-705's settings (section 6) |

With no tap for 5 seconds the CoreS3 goes to the IC-705 once it is set up, else to the demo.
To come back to the menu, press reset.

## 5. Set up the IC-705

On the IC-705 (MENU → SET → WLAN Set):

1. **WLAN**: ON, and connect the radio to your Wi-Fi network (Connection Type: Station; choose
   the network and enter its password).
2. **Connection Settings**: note the radio's **IP address**. The CoreS3 needs it every time, so
   give the radio a fixed address (DHCP off with a fixed IP, or a reservation in your router).
3. **Remote Settings**: Network Control ON; set a **network user** (ID) and **password**.

The CoreS3 is a network-remote client like RS-BA1 or wfview, and the IC-705 serves one
client at a time: close those programs before the CoreS3 connects. If the CoreS3 is reset while
connected, the radio keeps the old connection for about 90 seconds before it lets the CoreS3
in again.

## 6. Set up the CoreS3 (Wi-Fi and radio)

The settings are entered from a phone (or a PC) and kept in the CoreS3's flash. They are never
built into the firmware, and the setup page never shows a saved password.

1. On the menu, tap **Setup (Wi-Fi, radio)**. The CoreS3 becomes a Wi-Fi access point and shows:

   ```
   On a phone, join Wi-Fi
     DistillCW-setup
     password 12345678
   then open
     http://192.168.4.1
   ```

   The password is new every time Setup starts.
2. On the phone, join the Wi-Fi network **DistillCW-setup** with that password. The phone may
   warn that the network has no internet: stay connected.
3. Open **http://192.168.4.1** in the phone's browser and fill in the form:

   | Field | Enter |
   |---|---|
   | Network name (SSID) | The Wi-Fi network the IC-705 is on (2.4 GHz) |
   | Password | That network's password |
   | Radio address | The IC-705's IP address, e.g. `192.168.1.20` |
   | Network user | The IC-705's network user (Remote Settings) |
   | Network password | That user's password |

4. Press **Save and restart**. The CoreS3 saves the settings, restarts, and after 5 seconds on
   the menu connects to the radio.

The CoreS3 itself needs no address: it takes one from the network's DHCP server (any home router
or phone hotspot has one) and connects to the radio, so only the radio's address is entered.

To change a setting later, choose Setup again. The form shows what is saved except the
passwords; a password field left empty keeps the saved password.

About the networks and passwords:

- **Your Wi-Fi**: WPA2-Personal, 2.4 GHz. The network name may be up to 32 bytes and the
  password up to 64 characters (with a longer one the screen shows `no Wi-Fi`, and the serial
  log `SSID too long` or `password too long`). With the password left empty, the CoreS3 joins an open network.
- **DistillCW-setup** exists only while Setup runs. Its password is drawn at random each time
  Setup starts and is not saved; at most two devices can join it.
- **Where the settings are kept**: in the CoreS3's flash (the NVS region), not encrypted.
  Anyone with the CoreS3 and a USB cable can read the flash and the passwords in it. Before
  you lend or give the CoreS3 away, write the `full` image (section 3): it clears the settings.

## 7. Using it

The status line at the top shows what the CoreS3 is doing:

| Status | Meaning |
|---|---|
| `IC-705: joining <SSID>` | Joining the Wi-Fi network |
| `IC-705: no Wi-Fi (<SSID>)` | The network was not found or the password is wrong: check Setup |
| `IC-705: connecting to <address>` | Wi-Fi joined, logging in to the radio |
| `IC-705 7012.50 kHz CW  pitch 700` | Receiving: the radio's frequency, mode and CW pitch |

Below it:

- **The waterfall** (400–1200 Hz of the audio, time running left to right). The dotted cyan
  line is the radio's CW pitch. The yellow triangles in the strip on the right are the
  stations heard lately; the red line and triangle are the station being decoded.
- **The text** of that station. A new line starts when the station changes.
- **Other calls** heard lately, under the text.
- **The footer**: `LOCK <Hz>` (the station followed, at its audio frequency), `HOLD <Hz>` (one you
  chose with a tap) or `searching`, and `behind`, how far the text is behind the audio.

How to copy a station:

- **Tune the station in as you would by ear**: put it on the radio's CW pitch (zero beat it).
  The CoreS3 copies stations within 100 Hz of the pitch (of the station you tapped). While
  you only listen, it follows both sides of the QSO there: when the station has stopped
  for 0.8 s and another sends within that range, it moves to it. It never goes farther by
  itself, and once you have transmitted (for a minute after) it stays on your partner.
- **Tap** anywhere on the screen: move to the next station heard (the next triangle up in
  frequency; after the highest, the lowest). The footer shows `HOLD`.
- **Press for about 1 second**: go back to the station at the pitch.
- When you transmit, the CoreS3 starts again at the pitch as your transmission ends and
  takes the first station that calls within 100 Hz of it, no tap needed; if one nearer the
  pitch starts within 1.5 s, it moves to that one. Each move reads the last second or so
  again, so the start of the call is kept. When several call, the call of one you do not
  answer may show for a moment. A station farther off than another caller still needs a tap.

The text comes about 1 to 2 seconds after the sound (`behind` in the footer).

## 8. Troubleshooting

| What you see | What to do |
|---|---|
| The PC does not find the CoreS3 | Try another cable (some carry power only); use download mode (section 3) |
| The screen stays black after writing | Press reset. If it still does not start, write the `full` image at `0x0` |
| `IC-705 (needs Setup)` on the menu | Run Setup: some setting (network name, radio address, user) is missing |
| `no Wi-Fi` | Check the network name and password; the network must be 2.4 GHz |
| Stays at `connecting to …` | Check the radio's address, that Network Control is on, the user and password, and that no other remote program (RS-BA1, wfview) is connected. After a reset, wait about 90 seconds |
| The text follows the wrong station | Long-press to go back to the pitch, or tap until the station you want is marked red |
