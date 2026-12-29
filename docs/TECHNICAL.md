# The Shape of the Skull: technical write-up

For a plain-language introduction, start with the [README](../README.md).

If a neural network has to live inside a physical space, does the shape of that
space decide its anatomy?

**Yes, if the network has room to spare.** In a dumbbell with a narrow neck, a 300-neuron
network usually cuts itself into two separate networks: remove every wire that crosses the
neck and accuracy does not change. The same network in a plain strip never does this.
Smaller networks, which need every neuron, stay in one piece. So do networks with a wide
neck, and most networks with cheap wire.

When a network does split, the halves do not take one task each. They divide up the
*answers*: one half holds, say, "the left digit is a 3" and "the right digit is a 7", the
other half the rest.

![Round 5](../figures/skulls_round5.png)

## Setup

The network is plain NumPy with hand-written backpropagation. 300 neurons sit on a
2D sheet. It sees two handwritten digits at once and must name both. Each neuron sees
8 random pixels, and after that signals travel only through neuron-to-neuron wires.
Those wires are charged for their length, and neurons may trade places to shorten them.
Wires from the pixels are free. Wires to the outputs are free until round 3.

All containers have equal area. The strip has the dumbbell's proportions but no neck.
Images are scikit-learn's 8x8 digits. The two tasks are the same difficulty by design.

## Round 5: does it need spare neurons? Yes

The predictions were pushed to GitHub
([bc76802](https://github.com/ralegionc/shape-of-the-skull/commit/bc76802)) before any of
these 180 networks was trained. They are scored on 400 images that no earlier result was
scored on. A network counts as split if cutting every wire across the middle costs less
than 2 points of accuracy and both halves are in real use.

| Prediction | Result | Verdict |
|---|---|---|
| C0: the split replicates at 300 neurons | 11 of 12, accuracy 95.0% | held |
| C1: networks with nothing to spare still split | 0 of 12 at 100 neurons, 0 of 12 at 60 | **failed** |
| C2: strips do not split at any size | 0 of 60 | held |
| C3: wider necks join the halves | crossing wiring rises with width (rho 0.85); 2 of 12 split at the widest | held |
| C4: half or double the wiring price changes little | 4 of 12 at half price, 12 of 12 at double | **failed** at half price |

| Narrow neck | Neurons used | Split | Points lost by cutting (median) |
|---|---|---|---|
| 40 neurons | 100% | 0 of 12 | 56 |
| 60 | 100% | 0 of 12 | 51 |
| 100 | 97% | 0 of 12 | 29 |
| 150 | 93% | 1 of 12 | 22 |
| 300 | 80% | 11 of 12 | 0 |

| Neck half-width (bell radius = 1), 300 neurons | 0.1 | 0.3 | 0.5 | 0.7 |
|---|---|---|---|---|
| Split | 11 of 12 | 12 of 12 | 8 of 12 | 2 of 12 |

C1 was the test a critic would ask for, and it changed the headline. The neck still matters
at smaller sizes, since less wiring crosses it than crosses a strip, but it does not cut the
network in two.

**What this does not separate.** Smaller networks have fewer spare neurons, but they also sit
in smaller containers, where the neck is shorter and cheaper to cross, and their accuracy is
lower. Any of these could be the cause. Putting a small network in a large container with
empty places would tell them apart.

## Round 4: the split by answers, confirmed

Round 3 showed the split by answers by accident, so it was predicted in advance and
rerun on 12 new seeds per shape. One half is silenced, and the other chooses among the
answers whose output units it holds ("own") or those the silenced half holds ("other").

| Prediction | Result | Verdict |
|---|---|---|
| A1: own accuracy is at least 95% | 12 of 12 dumbbells, mean 98.2% (chance 21.5%) | **held** |
| A2: other accuracy is at chance | 22.2% (chance 21.5%) | **held** |
| A3: own accuracy is lower without a neck | 75.2% in the strip, p = 0.00002 | **held** |
| A4: the answers are not grouped by digit | 0 of 12 dumbbells grouped | **held** |

A2 follows almost directly from the missing wires. A3 is the test of shape: with the same
area and proportions but no neck, the two sides still depend on each other. "Own accuracy"
is a choice among about 5 answers, not all 10, so it is easier than the full task.

### Checks made afterwards (`cut.py`, 24 networks per shape from rounds 3 and 4)

| | Dumbbell | Strip |
|---|---|---|
| Accuracy, whole network | 96.6% | 96.3% |
| Wiring that crosses the middle | 0.01% | 9.2% |
| Accuracy with those wires removed | 96.5% | 55.9% |

- **The strip is not secretly split somewhere else.** Even along the straight line crossed
  by the least wiring, 6.8% crosses, and removing it leaves 65.9% accuracy.
- **The answers lean slightly toward one digit per half.** A4 only rules out strong
  grouping. The imbalance is 2.5 output units on average, where random sharing gives 1.8
  (p = 0.02). The strip leans too (3.4 against 1.8), so this is not caused by the neck.

## Round 3

Change: the 20 output units live inside the container, trade places like neurons, and pay
the same price per length for their wires. 12 new seeds per group, predictions written
first in [PREDICTIONS.md](../PREDICTIONS.md). "Midline sorting" is how well the container's
middle separates left-digit neurons from right-digit neurons, from 0.5 (chance) to 1.

| Prediction | Result | Verdict |
|---|---|---|
| K1: sealed networks split at the neck | 12 of 12 | held |
| K2: the network still works and uses both halves | 96.7% accurate, smaller half at least 41% | held |
| S1: paying for the readout sorts the tasks | 0.645 paid vs 0.640 free, p = 0.58 | **failed** |
| S2: each half takes one digit | 0 of 12 (needed 8) | **failed** |
| S3: tasks sort better with a neck than without | 0.645 vs 0.690, p = 0.86 | **failed** |
| S4: no wiring crosses the neck (from round 2) | 12 of 12 (needed 10) | **confirmed** |

The difference in S1 is 0.005 (95% interval -0.06 to 0.08). Free readout wires were
therefore not the main reason the tasks stayed mixed, which was the guess after round 2.

### What the halves do instead (found afterwards here, confirmed in round 4)

With one half silenced, the other was asked to choose among the answers whose output
units it holds, and then among the answers the silenced half holds.

| | Accuracy | Chance |
|---|---|---|
| Answers it holds | 98% (lowest 95%) | 22% |
| Answers held by the silenced half | 24% | 22% |

Of the readout wiring, 99.95% stays inside its own half, so the second row follows almost
directly from the wiring. The first row is the informative one: each half can tell its own
answers apart without help.

Likely reason, not tested: the output units compete only through the training loss, which
needs no wires. Keeping one digit's ten answers together would then save little wiring.
The slight lean found in round 4 suggests it saves a little, not nothing.

## Round 2

Two changes: neurons trade places by simulated annealing, so they can escape poor
layouts, and the neck is a third as wide. 12 unused seeds per group. The predictions
are in [PREDICTIONS.md](../PREDICTIONS.md), written before the run.

"Midline sorting" is how well the container's middle separates left-digit neurons from
right-digit neurons, from 0.5 (chance) to 1.

| Prediction | Result | Verdict |
|---|---|---|
| K1: two sealed networks split at the neck | 11 of 12 runs (needed 10) | held |
| Q1: an ordinary network's task border crosses the length | 2 of 12 (needed 9) | failed, but see below |
| Q2: tasks sort better in the dumbbell than the strip | 0.673 vs 0.648, p = 0.24 | **failed** |

**Q1 was a poor measure.** The sealed networks, which split perfectly, passed it in only
6 of 12 runs, because a gap between two lobes can be crossed at many angles equally
well. Q2 is the test to trust. Its difference is 0.026 (95% interval -0.05 to 0.10), so
a small neck effect is not ruled out. No ordinary network reached 0.9 midline sorting.

### What the figure showed (found afterwards, not predicted)

- **The neck went nearly silent.** 1% of neurons there were active after the first step,
  against 71% elsewhere. (Correction, 2026-12-28: this measure misses neurons that only
  relay pixels at the first step. Counting those, in round 3 about 1 of the neck's 7 places
  is in use.)
- **The wiring split in two.** The share crossing the middle was about 0% in all 12
  dumbbells and 6.8% in the strips (p = 0.00002).
- **The halves still need each other.** With one half silenced, the other reads its
  better digit 49% of the time and its worse digit 27% (chance is 10%). Together they
  reach 97%. They only meet at the final readout, whose wires are free.

The guess at this point was that free readout wires let two disconnected halves combine
their answers. Round 3 tested that and it was wrong.

![Round 2](../figures/skulls_round2.png)

## Round 1 (pilot)

![Round 1](../figures/skulls.png)

| Prediction (written before the run) | Result | Verdict |
|---|---|---|
| P0: no regions when wire is free | 1 of 8 runs beat shuffled labels | held |
| P1: regions form when wire costs | 12 of 12 discs, 12 of 12 dumbbells | held |
| P2: dumbbell splits across its length | 2 of 12 (needed 9, chance is 4) | **failed** |
| P3: disc has no preferred direction | Rayleigh p = 0.36 | not contradicted, weak evidence |
| P4: border cleaner in dumbbell than strip | 0.692 vs 0.697, p = 0.62 | **failed** |

Accuracy was 97.3% with the wiring cost and 98.4% without it.

The regions are patches, not halves. The best straight border sorts only about 69% of
neurons correctly (50% is chance), and only about 8% of neurons respond almost purely
to one digit. Border angles therefore describe a fuzzy border.
Round 2 showed that border angle is a poor test of a neck split, so P2 should carry little
weight.

### Why it may have failed

Two explanations, not separated here:

1. **The wires are too short to feel the walls.** The average wire spans 1.6 neuron
   spacings and the neck is about 4 wide, so a patch rarely meets the container's edge.
2. **Neurons get stuck.** Trading places is greedy. Restarting it from random positions
   on the same weights ended with 27% to 88% more wiring than training found, even
   taking the best of 5 tries, so it often stops in poor layouts.

`stuck.py` also forced a neck split on the trained weights, which needed 78% more
wiring. That does not settle it: those weights grew up around their old positions, and
the forced layouts were tidied by the same greedy method.

### Notes

The wiring cost was picked by judgement
on two tuning seeds, before looking at any border angle. `stuck.py` is exploratory.

## Related work

From nine searches and a partial read of two papers on 2026-12-28, so not a full review.

- **Wiring cost produces modules.** This is old and well established:
  [Jacobs and Jordan 1992](https://doi.org/10.1162/jocn.1992.4.4.323),
  [spatially embedded recurrent networks](https://www.nature.com/articles/s42256-023-00748-9),
  [wiring economics for artificial networks](https://academic.oup.com/pnasnexus/article/4/1/pgae580/7945115).
- **The recipe is not new.** Placing neurons in space, charging for length and swapping
  them during training is [Brain-Inspired Modular Training](https://arxiv.org/abs/2305.08746).
- **Shape already matters in brain-map models.** Changing a simulated cortex from square
  to rectangular [lines up its ocular dominance columns](https://pmc.ncbi.nlm.nih.gov/articles/PMC6672106).
- **Real brain positions have been tried.** [A 2026 preprint](https://arxiv.org/abs/2606.14975)
  compares measured neuron positions with a grid, but does not vary a container's outline.
- **Modules that own classes** have been produced with a
  [clusterability loss](https://arxiv.org/abs/2502.02470), which asks for them directly.

Not found: a network trained on tasks inside containers of different outlines, or one that
divides its answers between two halves at a neck. That may mean it was missed.

## Limits

- Small networks, small 8x8 digits, and two equally hard tasks. Only round 5 varies network
  size, neck width and wiring price, one at a time.
- The split by answers was tested at 300 neurons only.
- Why small networks stay whole is not settled: see the end of round 5.
- Wires are priced in a straight line, even where that line leaves the container.
- In rounds 1 to 4, settings were calibrated on separate seeds but on the same 397 test
  images. Round 5 uses 400 others, and its 300-neuron accuracy is about 1.5 points lower.
- Annealing beats greedy swapping (22 to 28% more wiring than the trained layout from a
  random start, against 81%) but does not guarantee the best layout.
- Predictions for rounds 1 to 4 were written before each run, but the project was not under
  version control then, so the file history cannot prove it. Round 5's can be checked.
- Why the answers split as they do is still a guess.

## Run it

```
pip install -r requirements.txt
python -m pytest -q     # gradient check, swap check, planted-border check
python run.py           # about 5 minutes with 8 workers, resumes if stopped
python analyze.py
python stuck.py

python run2.py          # round 2, about 4 minutes
python analyze2.py
python lobes.py
python lesion.py

python run3.py          # round 3, about 6 minutes
python analyze3.py
python answers.py

python run4.py          # round 4, about 3 minutes
python analyze4.py
python cut.py

python run5.py          # round 5, about 10 minutes
python analyze5.py
```

Saved results are included, so the analysis scripts work without retraining. Calibration:
`tune.py`, and `run2.py`, `run3.py` and `run5.py` with the word `tune`. Side checks: `unstick.py` (does annealing beat
greedy swapping) and `islands.py` (how connected the wiring is). `skull.py` holds the model.
