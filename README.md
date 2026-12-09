# Penny Watch

Penny Watch runs on a Raspberry Pi Zero 2 W and a camera module supported by
Picamera2. It watches for a US one-cent coin, waits until the coin sits still,
takes one still, and decides whether a person should look at it later.

The live loop stays small: a low-resolution preview, a circle check, and a
stability counter. Classification, color, and date reading happen afterward on
a single background worker, because the Zero 2 W has 512 MB of RAM and four
modest cores.

It does not grade coins and it does not prove varieties. It sorts out the
captures that match rules you can edit.

## Install on a fresh Pi Zero 2 W

Use **Raspberry Pi OS Bookworm, 64-bit**, Lite or with desktop. Bookworm's
camera stack is libcamera. You do not enable the legacy camera interface.

The Pi and your phone need to be on the same network. SSH is enough; a
desktop on the Pi spends RAM the scanner would rather have.

### 1. Camera and packages

```bash
sudo apt update
sudo apt install -y git python3-pip python3-venv python3-opencv python3-numpy \
  python3-picamera2 rpicam-apps tesseract-ocr
```

On an older Bookworm image the camera apps package may still be named
`libcamera-apps`. If `rpicam-apps` is not found, install that instead.

Confirm the camera before installing the app:

```bash
rpicam-still -o /tmp/penny-test.jpg
```

(`libcamera-still` is the older name for the same tool.) You should get a
photo. If this fails, the scanner will fail too.

### 2. App and service

```bash
git clone https://github.com/richard747/penny-sorter.git
cd penny-sorter
chmod +x scripts/install.sh
./scripts/install.sh
sudo systemctl enable --now pennywatch
```

`scripts/install.sh` installs the apt packages above if they are missing,
creates `.venv` with `--system-site-packages` (so it uses the apt builds of
OpenCV and Picamera2 instead of pip wheels), installs Flask, PyYAML, and
pytesseract, adds your user to the `video` group, and installs
`pennywatch.service`.

The service runs:

```bash
python -m pennywatch all --config /path/to/penny-sorter/config.yaml
```

That is the scanner plus the phone UI, started on boot, and restarted if it
crashes.

```bash
journalctl -u pennywatch -f          # logs
sudo systemctl restart pennywatch    # after you edit config.yaml
```

If you were not already in the `video` group, log out and back in (or reboot)
before debugging the camera from an SSH shell. The service itself picks up
the new group on its next start.

### 3. Open it on an iPhone

```bash
hostname -I
```

On the phone, open `http://<that-address>:8080`. mDNS often works too:
`http://raspberrypi.local:8080` (or whatever hostname you set).

The page is a normal site, not an installed app. Add it to the home screen if
you want an icon. Do not forward port 8080 to the public internet; the review
buttons are not locked down.

### Manual install, if you would rather not run the script

```bash
sudo apt update
sudo apt install -y git python3-pip python3-venv python3-opencv python3-numpy \
  python3-picamera2 rpicam-apps tesseract-ocr
git clone https://github.com/richard747/penny-sorter.git
cd penny-sorter
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
sudo usermod -aG video "$USER"
sudo cp scripts/pennywatch.service /etc/systemd/system/pennywatch.service
# Replace @ROOT@ with the repo path and @USER@ with your username in that unit file.
sudo systemctl daemon-reload
sudo systemctl enable --now pennywatch
```

Do not `pip install opencv-python` or `picamera2` on the Pi. The apt packages
are the ones linked against the system libcamera.

## Hardware

Keep the camera fixed. A stack of books, a tripod, or a printed arm is enough.
The detector assumes the penny is about the same size in every frame.

- **Distance.** Move the rig until the penny is about one third to one half of
  the frame width, and the whole coin is inside the frame. Clipped coins are
  rejected. A coin that is a tiny dot will not read a date. The preview
  overlay draws the circle it found.
- **Background.** Matte black felt or paper. The fast detector looks for a
  bright disk on a dark field (`detect.background` can be `light` or `auto`
  if you insist on a pale background).
- **Light.** One diffuse lamp from the side, or a cheap LED ring. A bare bulb
  aimed straight down turns the copper into a white hotspot, which fools the
  color check and wipes out the date. Keep sunlight from walking across the
  frame.
- **Camera Module 3** (autofocus). It can focus a few centimeters away. Leave
  `camera.focus_mode: continuous` until the date looks sharp in
  `rpicam-still`, then set `focus_mode: manual` and a `lens_position` so it
  stops hunting while a coin is arriving. The focus controls are ignored on
  cameras that have no autofocus.
- **Camera Module v2 and v1** (fixed focus). The stock lens is focused for
  room distances, not for a coin a few centimeters away. Either raise the
  camera until the date is acceptably sharp, or carefully rotate the lens
  (it is glued; a little heat and a gentle turn) and then lock it. A cheap
  clip-on macro lens also works. Do not expect a readable date at 5 cm with
  the lens untouched.
- **HQ camera or a USB UVC camera.** Picamera2 only covers the official
  camera modules. A USB camera is not wired up. For the HQ module, use a lens
  that can focus at the working distance and focus it by hand.
- **Memory.** The preview defaults to 320×240 and the still to 1600×1200.
  That is a compromise for 512 MB. Camera Module 3's full 12 MP frame is
  available by raising `camera.still_size`, but if the kernel starts killing
  `pennywatch`, put the size back. `dmesg` will mention an out-of-memory kill
  if that happens.

If the preview looks blue where the penny is orange, set `camera.swap_rb: true`
and restart. Picamera2's `RGB888` buffer is usually already in OpenCV's BGR
order; the switch is there for the copies that are not.

## Using it

1. Open the live page. The status line should say it is waiting.
2. Put the **reverse** down and hold still. After a few steady frames it
   captures once and asks you to take the coin away.
3. Within 25 seconds (`pairing.window_seconds`), put the **obverse** down the
   same way. The two stills are stored as one coin: design from the reverse,
   date and mint mark from the obverse.
4. Pick the coin up and wait until the status says it is ready. The next
   penny is ignored until the previous one has left the frame, so you do not
   get ten copies of the same cent.
5. Open **Review**. Flagged coins show the reason, the date and mint guess,
   and the confidences. **Keep**, **Mark reviewed**, and **Discard** only
   change the status. They do not delete the picture. Discarded coins leave
   the default pile and stay under "Everything flagged".

Wheat cents are recognized from the reverse. The obverse of a wheat cent is
the same Lincoln head as a 2024 cent, so the wheat rule does not fire until
that reverse has been seen.

Every capture is appended to `data/coins.json` and `data/coins.csv`, flagged
or not. Flagged images go to `data/review/<id>/`. Unflagged images go to
`data/passed/<id>/` when `storage.retain_unflagged_images` is true.

## What gets flagged

Rules live in `config.yaml` under `flags`. Restart the service after edits.

| Rule | Default | Meaning |
| --- | --- | --- |
| `flag_wheat` | on | Reverse looks like a Wheat cent (1909–1958). |
| `flag_pre_1982_copper` | on | A read year before 1982. These are 95% copper (about 3.1 g). This is a metal flag, not a rare-date flag. 1943 is excluded because circulating 1943 cents are steel. |
| `key_dates` | the list in the file | 1909-S and 1909-S VDB, 1914-D, 1922 no-D, 1931-S, 1955 doubled die, 1969-S doubled die, 1972 doubled die, 1982 small date, 1983 doubled die reverse, 1992 close AM, 1998–2000 wide AM, 1960 small date, 1970-S small date. |
| `flag_composition_mismatches` | on | A 1943 that looks copper, or a 1944 that looks like steel. |
| `flag_low_classification` | below 0.45 | The design call is weak. |
| `flag_low_ocr` | below 0.40 | The obverse date was missing or not trusted. A reverse skips OCR, because the date is not on that side. |

`mint: none` means no mint mark (Philadelphia before 2017). `mint: any` ignores
the mint mark. `match_if_mint_unknown: true` also flags the year when the mint
mark was not read, and the text says it is only possible. A confident 1955-D
is not called a doubled die. A 1955 with no mint mark is.

Variety lines (doubled die, small date, close AM, wide AM, VDB) are
instructions for you. Nothing in this program can see those dies.

## Accuracy, and how to make it better

The detector is the reliable part, if you give it the setup above: dark
background, coin fully in frame, fixed height. The rest is a lightweight
guess and the defaults are honest about that.

- **Design.** Edges inside the coin are compared with five schematic drawings
  (obverse, wheat, memorial, bicentennial, shield) at a few rotations. On
  those drawings the tests are strict. On a real penny the score drops, and a
  weak score is flagged for review instead of trusted. Memorial and the 2009
  series are the easiest to confuse. 2009 had four different reverses; the
  "bicentennial" class is one log-cabin-like schematic, not a model of all
  four.
- **Color.** A gray, low-saturation coin is called steel. A bright
  yellow-orange coin is called zinc. Everything else reddish is called
  copper. Zinc cents are copper-plated, so they often look like copper. Treat
  the color as a hint. The pre-1982 flag follows the **date**, not the color.
  A genuine 1943 copper error is flagged only when the color check is
  confident it is not steel, so a bad white balance can hide it.
- **Date and mint.** Tesseract reads the date after the still is rotated so
  the bust is on the left. The mint mark is matched against D, S, and P drawn
  in the same font the synthetic tests use. On a real cent both are small and
  often worn. Failure is normal. The coin is then flagged "needs a look"
  rather than given a made-up year. An empty mint box is recorded as no mint
  mark only when there is almost no ink there.

To improve it with your own photos, taken on this rig:

1. Save clear examples into `references/<class>/` (`obverse`, `wheat`,
   `memorial`, `bicentennial`, `shield`). Up to six per class are used as
   extra templates. Restart the service.
2. For more than a handful, put them in `dataset/<class>/` and run:

   ```bash
   .venv/bin/python -m pennywatch train --dataset dataset --out models/penny.npz
   sudo systemctl restart pennywatch
   ```

   That writes one gradient-histogram prototype per class (a NumPy file, not
   a TensorFlow model, so TensorFlow does not have to fit on the Pi). The
   scanner blends it with the schematics when `models/penny.npz` is present.
   Include tilted and worn examples. Twenty or more pictures per class is a
   reasonable start.

Tuning that is worth doing before you collect a dataset: `detect.min_radius_frac`
and `max_radius_frac` if your camera height is unusual, `flags.min_ocr_confidence`
if almost everything is flagged for a bad date, and `camera.still_size` if the
date is only a few pixels tall.

## Try it without a Pi

The synthetic images in `samples/` are drawings, not photographs. They are
there so the tests and the mock camera have something deterministic to see.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
# Optional, for the OCR tests: sudo apt install tesseract-ocr
.venv/bin/python -m pytest
.venv/bin/python -m pennywatch all --config config.demo.yaml
```

The demo replays `samples/demo` in a loop and serves the UI at
`http://127.0.0.1:8080`. It will keep logging the same two drawn coins until
you stop it.

Other commands:

```bash
python -m pennywatch run                  # scanner only
python -m pennywatch web                  # UI only, for an existing data/
python -m pennywatch classify samples/crop_wheat.png
python -m pennywatch generate-samples     # rewrite samples/
```

## Layout

| Path | Role |
| --- | --- |
| `pennywatch/` | Scanner, rules, OCR, store, web UI |
| `config.yaml` | The file to edit on the Pi |
| `config.demo.yaml` | Mock camera |
| `samples/` | Synthetic frames and a short demo sequence |
| `references/` | Optional real photos, one folder per class |
| `scripts/install.sh` | Bookworm install |
| `scripts/pennywatch.service` | systemd unit |
| `tests/` | pytest, no hardware required |

## Known limitations

- One coin at a time, fully inside the frame, on a plain background. A second
  coin, a bright ring light reflection, or a busy table will confuse the
  circle check.
- Obverse and reverse are separate looks at the same object. They are linked
  only if both arrive within the pairing window. There is no tracker that
  follows a coin you flip in place.
- Wheat, memorial, shield, and the 2009 reverses are template guesses.
  Doubled dies, small dates, close AM, wide AM, and VDB are never detected.
  The log asks you to check when the date is one of those.
- Date and mint OCR will often fail on real cents. That failure is recorded
  with a low confidence and, by default, flagged.
- The color check cannot weigh a coin. 1982 copper and zinc have to be
  weighed (about 3.1 g versus 2.5 g). The flag only means "this year is
  transitional."
- The phone site is a single-user page on your LAN. It has no login.
- USB webcams and the old `raspistill` camera stack are not supported.
