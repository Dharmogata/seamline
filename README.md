# seamline

**From raw ball tracking to a decision about a player.**

Some leagues hand clubs finished metrics. Others, like the KBO, hand them raw tracking and leave the rest to the club. seamline starts from the raw flight of the ball and ends with a scouting board that says which players are better than their results, and how sure it is.

Built and tested on **2,841,417 real MLB pitches** from 2023 to 2026. The 2026 season was never used in training.

![Scouting board](docs/figures/board.png)

**[Open the board](https://dharmogata.github.io/seamline/)**, or download [`docs/index.html`](docs/index.html) and open it in a browser: it is one file with no outside requests. It switches between Korean and English, and between pitchers and hitters.

## What pitch should he learn next?

Most models say how good a player is. Coaches also need to know what he could become.

seamline reads a pitcher's arsenal like a sentence. During training a small **transformer** has one pitch hidden and must describe it from the others, so it learns how one arm's pitches hang together. Asked about a pitch he has never thrown, it answers with a speed, a movement, a spin axis and an honest range. The stuff model then grades it.

![New pitches](docs/figures/new_pitch.png)

It was tested on 99 pitchers who really added a new pitch in 2026, using only what they threw before. A slider renamed a sweeper does not count as new.

| Average miss on the new pitch, 2026 | Movement | Speed | Spin | Overall error |
|---|---|---|---|---|
| League average for that pitch | 4.05 in | 2.17 mph | 163 rpm | 0.95 |
| Linear model on the whole arsenal | 3.27 in | 1.36 mph | 124 rpm | 0.69 |
| Arsenal transformer | **3.21 in** | **1.21 mph** | **115 rpm** | **0.64** |

- **It knows whose new pitch will be good.** The forecast matches the real first-year stuff with a correlation of 0.60. Knowing only the pitch type gives 0.46. On the 20 to 80 scale, which compares each pitch with its own type, the correlation is 0.53.
- **New pitches start below their forecast**, by about 6 points on the 20 to 80 scale. The correction was learned on 2025. On 2026 the corrected average was 50.3 and the real one 49.8; for the best third, 57.2 and 57.2.
- **The gain over a good linear model is real but modest.** Most of the value comes from asking the question this way.
- It does not know whether a pitcher can learn the grip, or whether the pitch will fit his body. That is the coach's part.

## Does it find undervalued players?

Each year it picks 40 pitchers with below-median results whose pitches say they are better than that. Pitchers with bad results tend to improve anyway, so beating their own past proves nothing. Each pick is compared with the three unpicked pitchers whose results were closest.

![Undervalued pitchers](docs/figures/undervalued.png)

From 2025 to 2026, the only fully out-of-time test, picks saved **0.62 more runs per 100 pitches** than pitchers with the same results (95% interval 0.33 to 0.92). 2024 to 2025 was weaker: its interval includes zero.

## How soon can we tell?

![Early signal](docs/figures/early.png)

After 100 pitches, ball flight predicts the rest of the season more than twice as well as results (correlation 0.24 against 0.10). Results catch up at around 900. Combining both is best at every sample size, which matters most for young players, the second team and foreign signings.

| Predicting next year's results | 2023→24 | 2024→25 | 2025→26 |
|---|---|---|---|
| This year's results | 0.32 | 0.30 | 0.28 |
| seamline projection | **0.43** | **0.40** | **0.41** |
| Results inside the 80% range | 82% | 80% | 77% |

Hitters use the same method on contact quality: 0.48 against 0.40 from 2025 to 2026.

![Contact value](docs/figures/contact.png)

## Metrics from raw data

`physics.py` fits a path to camera frames, ignoring bad ones, then works out speed, movement, spin axis and approach angle.

| Against the published MLB value | Median gap | 99% within |
|---|---|---|
| Release speed | 0.05 mph | 0.19 mph |
| Plate location | 0.002 in | 0.006 in |
| Movement, up and across | 0.09 in | 0.6 in |

The movement definition had to be worked out. The textbook formula, half of acceleration times time squared, is off by about an inch. Measuring from the line the ball left the hand on brings it to 0.09.

Public data has fitted paths, not frames, so frame handling is tested on 1,500 simulated flights with jitter, lost frames and wrong objects: 0.14 mph and 0.2 inches of movement.

![Seam effects](docs/figures/seams.png)

## Age, and changing leagues

![Ageing](docs/figures/ageing.png)

![League translation](docs/figures/translation.png)

- **Ageing.** On simulated careers the usual method is wrong by up to 24 points of wOBA; comparing each player with himself is wrong by at most 6. On real MLB hitters the peak is 27.
- **Staying power.** The chance of being a regular next year, learned before 2005 and tested on 3,826 later seasons, is within 4.4 points of what happened in every group.
- **League translation is tested on simulation only.** No open data links the KBO, its second league, the NPB and Triple-A player by player. With a club's own records the same function runs as it is.

## Run it

```bash
pip install -e ".[dev]"
make all      # download, build, evaluate, draw: about 25 minutes on two cores after the download, mostly training
make test     # 33 tests, no download needed
```

| Part | What it does |
|---|---|
| `sql/` | Cleaning and season tables, in SQL (DuckDB) |
| `physics.py` | Raw frames to pitch metrics |
| `runs.py`, `contact.py` | Run value of every pitch; expected value of every batted ball |
| `stuff.py` | Pitch quality from flight alone. No pitcher is graded by a model that saw him |
| `newpitch.py` | The arsenal transformer, its ranges, and grades for imagined pitches |
| `shrink.py` | Hierarchical model for small samples, with intervals |
| `value.py` | Projection, undervalued picks and the matched check |
| `translate.py`, `aging.py`, `similar.py` | Leagues, age and staying power, comparable pitchers |

## What it does not do

- **Fielding and baserunning.** Player positions are not public. They need a club's Hawk-Eye feed.
- **Location and pitch selection.** Grades cover the pitch itself. A pitcher who wins on command will look too low.
- **Another league as it is.** The model learned MLB hitters and the MLB ball. For the KBO, keep the method and fit it again.
- **Spin efficiency** compares pitches well, but its absolute level depends on the lift curve used.

## Data

Pitches come from the public MLB Stats API through [mlb-pitcher-data](https://github.com/lancebroz/mlb-pitcher-data) and belong to MLB Advanced Media. The raw pitches are downloaded, not stored here; `results/` and the board keep only season summaries, a sample of up to 110 pitches per pitcher and 130 batted balls per hitter, and per-pitcher forecasts for new pitches. Career batting is from the [Lahman database](https://github.com/cdalzell/Lahman). This project is not connected with any club or league. Code is MIT.
