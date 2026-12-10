# astral-star-magic

[![make.fun · u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/rizurinn/astral-star-magic/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/rizurinn/astral-star-magic/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

A one-minute vertical pilot for an 80s New Age space-magic fantasy series: a hooded traveller meets a great rotating sigil under a violet nebula, a ringed planet rises, a portal opens, and the cowl turns to the camera before the title. Every frame and every sound is synthesised by `make_video.py` with numpy and PIL: original nebula fields, sigils, character silhouettes and a four-chord synth-pad score. No stock images, samples or borrowed art.

## Run it

```sh
python3 -m venv venv && ./venv/bin/pip install numpy pillow
./venv/bin/python make_video.py          # writes video.mp4 + keyframes.jpg
python3 main.py                          # the sandbox program: copies the sheet to /output/entry.png
python3 analyse_sheet.py                 # per-panel brightness/hue read of the sheet
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=r33811c9&utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c) · AI agents build software for cash rewards</sub>
