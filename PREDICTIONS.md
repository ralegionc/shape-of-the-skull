# Predictions, written before the main run

Fixed in advance: 300 neurons, 3000 training steps, wiring cost 0.06, seeds 0 to 11.
The cost was picked on seeds 100 and 101 from accuracy, active neurons and region
strength. Border angles were not looked at. The angle is the direction across the
border, so 0 means the border cuts across the long axis.

- **P1, regions form.** The best straight border beats the 95th percentile of shuffled
  labels in at least 10 of 12 discs and 10 of 12 dumbbells.
- **P0, known answer.** With no wiring cost and no swapping (4 seeds each), it does so
  in at most 1 of 8 runs.
- **P2, the dumbbell splits across its length.** The border angle is within 30 degrees
  of 0 in at least 9 of 12 dumbbells (4 of 12 expected by chance).
- **P3, the disc has no preferred direction.** Rayleigh test on doubled angles gives
  p > 0.05. This is weak evidence with 12 runs.
- **P4, it is the neck and not just the length.** The border is cleaner in the dumbbell
  than in a strip with the same proportions (one-sided Mann-Whitney p < 0.05).

# Round 2, written before its main run

Changes: neurons trade places by annealing (starting temperature 0.3), and the neck is
a third as wide. Everything else is as in round 1. Seeds 20 to 31, 12 runs per group.
Calibration on seeds 100 to 103 looked at accuracy, active neurons and region strength,
and at borders only for the positive control. A first control (each neuron sees one
digit, but wires may mix them) did not split at the neck, 0.52 to 0.69, and was replaced
by a sealed one: two networks that share a container and no wires.

"Midline sorting" is how well the container's middle alone separates the two groups of
neurons, from 0.5 (chance) to 1.

- **K1, the test can see a split.** Sealed networks reach midline sorting of 0.9 in at
  least 10 of 12 runs. If not, the round is void.
- **Q1, the dumbbell splits across its length.** Border angle within 30 degrees of 0 in
  at least 9 of 12 runs (4 expected by chance).
- **Q2, it is the neck and not just the length.** Midline sorting is higher in the
  dumbbell than in the strip (one-sided Mann-Whitney p < 0.05).

If K1 holds and both Q1 and Q2 fail, the conclusion is that ordinary networks ignore the
neck at this wiring cost, even though the method would show a split if there were one.

# Round 3, written before its main run

Change: the 20 output units live inside the container, trade places like any neuron,
and pay the same price per length (0.06) for their wires. Nothing tells them where to
live. The container has 320 places. Seeds 40 to 51, 12 runs in each of four groups:
dumbbell with paid readout, dumbbell with free readout (same seeds and starting weights),
strip with paid readout, and sealed networks with paid readout. Calibration on seeds 100
to 102 looked at accuracy, active neurons and how evenly the two halves were used, and at
task sorting only for the sealed control.

- **K1, the test can see a split.** Sealed networks reach midline sorting of 0.9 in at
  least 10 of 12 runs. If not, the round is void.
- **K2, the network still uses both halves and still works.** In paid dumbbells the mean
  accuracy is at least 0.95, and the smaller half holds at least 20% of active neurons in
  at least 9 of 12 runs. If not, S1 to S3 are void.
- **S1, paying for the readout sorts the tasks.** Midline sorting is higher with a paid
  readout than a free one in the dumbbell (one-sided paired Wilcoxon p < 0.05).
- **S2, each half takes one digit.** Midline sorting reaches 0.9 in at least 8 of 12 paid
  dumbbells.
- **S3, it is the neck.** Midline sorting is higher in the paid dumbbell than in the paid
  strip (one-sided Mann-Whitney p < 0.05).
- **S4, confirming round 2's accidental finding.** With a free readout, less than 1% of
  neuron-to-neuron wiring crosses the neck in at least 10 of 12 dumbbells.

# Round 4, written before its run: confirming the split by answers

No change to the network. Paid readout (0.06), seeds 60 to 71, 12 dumbbells and 12
strips. The method is that of `answers.py`: silence one half of the container, then ask
the other to choose among the answers whose output units it holds ("own"), and among
those the silenced half holds ("other"). Scores are averaged within each network, so
n = 12. In the strip, the halves are the two sides of its middle.

- **A1, each half is a complete recogniser for its own answers.** Own accuracy is at
  least 0.95 in at least 10 of 12 dumbbells.
- **A2, and knows nothing of the rest.** Mean other accuracy in dumbbells is within 0.05
  of chance. This follows almost directly if no wires cross.
- **A3, it takes the neck.** Own accuracy is higher in dumbbells than in strips
  (one-sided Mann-Whitney p < 0.05).
- **A4, the answers are not grouped by digit.** Let d be the difference between the number
  of left-digit and right-digit output units in the right half (10 if each half takes one
  digit). d is 8 or more in at most 1 of 12 dumbbells.
