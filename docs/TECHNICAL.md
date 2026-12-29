# The Shape of the Skull: technical write-up

For a plain-language introduction, start with the [README](../README.md).

If a neural network has to live inside a physical space, does the shape of that
space decide its anatomy?

**Yes, if the network has enough neurons.** In a dumbbell with a narrow neck, a 300-neuron
network usually cuts itself into two separate networks: remove every wire that crosses the
neck and accuracy does not change. The same network in a plain strip never does this.
Networks of 100 neurons or fewer almost never split, even in the large container (round 6).
Networks with a wide neck, and most networks with cheap wire, also stay in one piece.

When a network does split, the halves do not take one task each. They divide up the
*answers*: one half holds, say, "the left digit is a 3" and "the right digit is a 7", the
other half the rest. Which half gets which answer depends mostly on where the output units
happened to start (round 7).

![Round 5](../figures/skulls_round5.png)

## Setup

The network is plain NumPy with hand-written backpropagation. 300 neurons sit on a
2D sheet. It sees two handwritten digits at once and must name both. Each neuron sees
8 random pixels, and after that signals travel only through neuron-to-neuron wires.
Those wires are charged for their length, and neurons may trade places to shorten them.
Wires from the pixels are free. Wires to the outputs are free until round 3.

All containers have equal area. The strip has the dumbbell's proportions but no neck.
Images are scikit-learn's 8x8 digits. The two tasks are the same difficulty by design.

## Round 7: spare neurons, shared answers, other tasks

The predictions, code and calibration were pushed
([6dea092](https://github.com/ralegionc/shape-of-the-skull/commit/6dea092)) before any of
these 156 networks was trained. Digits are scored on 400 images that were training images in
every earlier round and are held out here. Seeds 140 to 151.

![Round 7](../figures/skulls_round7.png)

| Prediction | Result | Verdict |
|---|---|---|
| F0: two digits, 300 neurons still split | 12 of 12 | held |
| F1: four digits, 300 neurons mostly stay whole (at most 6 split) | 9 of 12 split | **failed** |
| F2: four digits, 600 neurons, same container size, split | 11 of 12 | held |
| G1: neurons that see one digit still do not give one digit per half | 0 of 12 grouped | held |
| G2: a fully sorted start stays sorted | 12 of 12 grouped | held |
| G3: the sorted start ends cheaper than the random start | cheaper in 5 of 12, p = 0.77 | **failed** |
| H1: letters split | 11 of 12 | held |
| H2: one clear and one noisy digit split | 12 of 12 | held |
| H3: strips do not split (at most 2 of 12 in each arm) | 0, 0, 0 and 1 of 12 | held |

| Narrow neck | Accuracy | Neurons used | Split | Grouped by image |
|---|---|---|---|---|
| two digits | 95.9% | 80% | 12 of 12 | 1 of 12 |
| three digits | 94.2% | 88% | 12 of 12 | 0 of 12 (first against last digit) |
| four digits | 92.2% | 92% | 9 of 12 | 0 of 12 (first against last digit) |
| four digits, 600 neurons | 95.4% | 86% | 11 of 12 | 1 of 12 (first against last digit) |
| outputs start sorted | 96.0% | 70% | 12 of 12 | 10 of 12 |
| each neuron sees one digit | 96.3% | 76% | 12 of 12 | 0 of 12 |
| one digit each, all start sorted | 96.4% | 67% | 12 of 12 | 12 of 12 |
| letters | 84.2% | 83% | 11 of 12 | 0 of 12 |
| clear and noisy digit | 95.2% and 70.5% | 85% | 12 of 12 | 1 of 12 |

- **The spare-neuron guess is not supported.** With twice the work, 9 of 12 networks still
  split. By the reading fixed beforehand this is between support and rejection (10 or more).
  More work does make cutting cost slightly more (p = 0.002 on points lost, not registered),
  but the change in split counts is not significant (12 against 9, p = 0.22), nor is the
  recovery with 600 neurons (9 against 11, p = 0.59). The share of neurons in use does not
  predict splitting either: four digits at 300 neurons use 92% and mostly split, while in
  round 6 two digits at 150 neurons used 93% and mostly did not.
- **The division of answers comes from the starting layout.** Each half can take one image:
  such a layout is stable when it is the starting point. It just is not reached from a random
  start, even when no neuron sees both images. Checked afterwards: from random starts, 83%
  (both digits seen) and 85% (one digit seen) of the outputs end in the half where they
  started, against 50% by chance.
- **Sorted is not measurably better.** G3 failed, so there is no evidence that the network
  misses a cheaper solution. The sum in G3 is almost entirely wiring, and the optimiser does
  not minimise exactly that sum, so this is a weak test of which layout is best.
- The layout was fixed by the annealing schedule used here. A slower or hotter one might
  forget the start.
- Moving the limit for a split to 1 or 5 points gives 7 or 9 of 12 for four digits, so F1
  fails at either. With 1 point, F2 would also fail (9 of 12). Six networks retrained from
  scratch came out bit for bit identical.

## Round 6: network size or container size? Mostly network size

In round 5 the small networks also had small containers. Here the two are separated, with
228 new networks (seeds 120 to 131). The large container has 320 places, enough for 300
neurons and the 20 outputs.

![Round 6](../figures/skulls_round6.png)

| Split, out of 12 (narrow neck) | 60 neurons | 100 | 150 | 300 |
|---|---|---|---|---|
| **fit**: container just large enough | 0 | 0 | 3 | 12 |
| **holes**: large container, random fixed gaps | 1 | 1 | 10 | |
| **roam**: large container, free to move into gaps | 0 | 0 | 1 | |

| Split, out of 12 | squeezed to the 60-neuron size | 100 | 150 |
|---|---|---|---|
| **squeezed**: 300 neurons in a small container | 4 | 8 | 10 |

| Prediction | Result | Verdict |
|---|---|---|
| E0: 300 neurons split, 100 do not | 12 of 12, 0 of 12 | held |
| E1: with holes, small networks still do not split | 1 of 12 at 60, 1 of 12 at 100 | held |
| E2: free to move, small networks gather in one room | 12 of 12 at 60, 12 of 12 at 100 | held |
| E3: 300 neurons squeezed to the 100-neuron size split less often (at most 8 of 12) | 8 of 12 | held, exactly at the limit |
| E4: strips with holes do not split | 0 of 36 | held |

- **The number of neurons matters.** In the same small container, 0 of 12 networks split with
  100 neurons and 8 of 12 with 300 (Fisher p = 0.001). In the same large container it is
  1 of 12 against 12 of 12.
- **The container matters too, near the boundary.** At 150 neurons, the large container takes
  it from 3 of 12 to 10 of 12 (p = 0.01; not a registered test). Squeezing 300 neurons
  lowers the count from 12 to 4 at the smallest size (p = 0.001), but 8 against 12 at the
  100-neuron size is not significant alone (p = 0.09).
- **A larger container always thins the bridge.** With holes, less wiring crosses the middle
  at every size (3.4% to 0.4% at 100 neurons). But the few wires left still matter: cutting
  them costs a median of 27 points at 100 neurons.
- **Free to move, a small network does not split, it huddles.** It fills one room and leaves
  the other to a few unused neurons. These networks lose nothing when cut, because there is
  nothing on the other side, so they do not count as split.
- Moving the limit for a split from 2 points to 1 or 5 changes no conclusion at 60 or 100
  neurons. Four networks retrained from scratch came out bit for bit identical.

**What is still open.** This shows that the count of neurons matters, not why. Having neurons
to spare is the natural guess, but it was not manipulated here, and round 7 did not support it. Stretching a container is
also the same as raising the price of wire, so "container size" and "wire price" are one
effect in this model. The predictions were written before the run but not committed, so
their date cannot be checked. The 400 test images were already used to score round 5.

## Round 5: does it need spare neurons?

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
lower. Any of these could be the cause. Round 6 separates the first two.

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

- Small networks and small images: 8x8 digits, and 16x16 letters in one arm. Only rounds 5
  and 6 vary network size, container size, neck width and wiring price.
- The split by answers was tested at 300 neurons only.
- Why small networks stay whole is not known. Round 7 did not support the spare-neuron guess.
- Wires are priced in a straight line, even where that line leaves the container.
- In rounds 1 to 4, settings were calibrated on separate seeds but on the same 397 test
  images. Rounds 5 and 6 use 400 others, and their 300-neuron accuracy is about 1.5 points lower.
- Annealing beats greedy swapping (22 to 28% more wiring than the trained layout from a
  random start, against 81%) but does not guarantee the best layout.
- Every round's predictions were written before its run, but only those of rounds 5 and 7
  were committed first, so only those can be checked in the file history.
- The answers split as they do mostly because of the starting layout, under this annealing
  schedule. Other schedules were not tried.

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

python run6.py          # round 6, about 15 minutes
python analyze6.py

python run7.py          # round 7, about 30 minutes
python analyze7.py
python figure7.py
```

Saved results are included, so the analysis scripts work without retraining. Calibration:
`tune.py`, and `run2.py`, `run3.py` and `run5.py` with the word `tune`. Side checks: `unstick.py` (does annealing beat
greedy swapping) and `islands.py` (how connected the wiring is). `skull.py` holds the model.
