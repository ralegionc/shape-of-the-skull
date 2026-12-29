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

# Round 5, committed and pushed before its run: does it need spare neurons?

The dumbbell's neck is nearly empty, and at 300 neurons about a fifth are unused. So the
split might only happen because the network can afford it. This round uses smaller
networks with nothing to spare, and varies neck width and wiring price.

- Seeds 80 to 91, 12 runs per arm, 15 arms, listed in `run5.py`. Everything else as in
  rounds 3 and 4, with paid readout.
- **New test images.** The 400 final images were in the training set in earlier rounds and
  no result was ever scored on them. Here they are held out of training. Calibration never
  used them.
- Calibration (seeds 100 to 102) looked only at accuracy and the share of neurons used:
  100% at 40 neurons, 98% at 60, 96% at 100, 91% at 150, 80% at 300.
- A neuron counts as used if its output varies at some step and a wire above 0.01 carries
  that step onward.

A network counts as **split** if removing every wire that crosses the container's middle
costs less than 2 points of accuracy, and each half holds at least 20% of the used neurons.

- **C0, replication on unseen images.** At 300 neurons with the narrow neck, at least 10 of
  12 split, and mean accuracy is at least 0.95.
- **C1, the critic's test.** Narrow-neck networks with nothing to spare still split: at least
  10 of 12 at 100 neurons, and at least 10 of 12 at 60. If C1 fails, the headline must be
  narrowed to networks that have neurons to spare.
- **C2, it is still the neck.** At each size, at most 2 of 12 strips split.
- **C3, wider necks join the halves.** Across neck half-widths 0.1, 0.3, 0.5 and 0.7 at 300
  neurons, the share of wiring that crosses the middle rises with width (one-sided Spearman
  p < 0.05), and at most 2 of 12 split at 0.7.
- **C4, the price does not matter much.** At half and at double the wiring price, at least
  10 of 12 narrow-neck networks split.

The 40 and 150 neuron arms are reported without a prediction. Smaller containers also have
a shorter neck measured in neuron spacings, which works against a split.

# Round 6, written before its run: network size or container size?

Small networks did not split in round 5, but they also sat in smaller containers, with
shorter wires and shorter necks. This round separates the two.

- **fit**: each network in a container that just holds it, as before.
- **holes**: 60, 100 or 150 neurons (plus 20 outputs) in the 320-place container that the
  300-neuron network fills. The empty places are picked at random and stay empty, so both
  rooms are occupied and the neck has its full length.
- **roam**: the same, but neurons may move into the empty places.
- **squeezed**: 300 neurons in a container shrunk to the size a 60, 100 or 150 neuron
  network would get. No empty places, all distances shorter.
- Strips for **holes** and **roam**. Seeds 120 to 131, 12 runs per arm, 19 arms, 228
  networks. Everything else, including the definition of split, as in round 5.
- Calibration (seeds 100 to 102, narrow neck, holes and roam) showed only accuracy and
  neurons used. Accuracy with holes was 0.87, 0.92 and 0.94 at 60, 100 and 150 neurons.
- Known beforehand: squeezing a container is the same as cutting the wiring price by the
  same factor. Squeezing to the 60-neuron size is half price, which gave 4 of 12 in round 5.
  So E3 is only partly a guess.

How the main result will be read, at 100 neurons with **holes**: 10 or more of 12 split means
the container was the reason small networks stayed whole. 2 or fewer means it was not. Anything
between means both matter.

- **E0, replication.** 300 neurons: at least 10 of 12 split. 100 neurons, fit: at most 2.
- **E1, a big container is not enough.** With holes, at most 2 of 12 split at 60 and at
  most 2 of 12 at 100.
- **E2, given the choice, small networks gather in one room.** With roam, the emptier room
  holds under 20% of the used neurons in at least 10 of 12 networks, at 60 and at 100.
- **E3, spare neurons are not enough either.** 300 neurons squeezed to the 100-neuron size
  split less often than at full size: at most 8 of 12.
- **E4, it is still the neck.** At most 2 of 12 strips with holes split, at each size.

These were not committed or pushed before the run, so unlike round 5's their date cannot be
checked by others. The 400 test images are the ones round 5 was scored on.

# Round 7, written before its run: spare neurons, shared answers, other tasks

Three questions left open by round 6. Seeds 140 to 151, 12 runs per arm, 13 arms in
`run7.py`, 156 networks. Narrow neck unless stated. Everything else as in round 5,
including the definition of split. Digits are scored on 400 images that were training
images in every earlier round, held out here. Calibration never showed them.

Calibration (seeds 100 to 102, narrow neck) showed only accuracy and neurons used:

| Arm | Accuracy | Neurons used |
|---|---|---|
| two digits, 300 neurons | 0.95 | 81% |
| three digits, 300 | 0.93 | 89% |
| four digits, 300 | 0.91 | 92% |
| four digits, 600, squeezed into the same container | 0.94 | 87% |
| two digits, outputs start sorted by digit | 0.96 | 73% |
| each neuron sees one digit | 0.96 | 77% |
| each neuron sees one digit, everything starts sorted | 0.96 | 66% |
| two letters (16x16, drawn from matplotlib's fonts) | 0.87 | 84% |
| one clear digit, one noisy digit | 0.95 and 0.70 | 87% |

The letters were made easier once, because accuracy was only 0.71 at first.

**Does a network need spare neurons to split?** Same 300 neurons, more work.

- **F0, replication.** Two digits: at least 10 of 12 split.
- **F1, more work joins the halves.** Four digits: at most 6 of 12 split.
- **F2, more neurons part them again.** Four digits with 600 neurons in a container of the
  same size: at least 10 of 12 split.
- Reading: F1 and F2 both holding supports the spare-neuron guess. 10 or more of 12 splitting
  with four digits and 300 neurons rejects it. Four digits also bring 20 more output units
  and pixels, so F1 alone would not be enough. Three digits is reported without a prediction.

**Why do the halves share out the answers?** Let d be the difference between the number of
left-digit and right-digit outputs in the right half. A network is *grouped* if d is 8 or
more. Two candidate reasons: every neuron sees both digits, or the network gets stuck near
its random starting layout.

- **G1, it is not the mixed input.** When each neuron sees one digit but starts anywhere, at
  most 4 of 12 networks are grouped. 8 or more would mean mixed input was the reason.
- **G2, it is the starting layout.** When each neuron sees one digit and everything starts
  sorted, at least 10 of 12 are grouped at the end.
- **G3, one digit per half would be better.** The sorted start ends with a lower total cost
  (training loss plus wiring) than the random start, both with one digit per neuron
  (one-sided paired Wilcoxon p < 0.05). The calibration table already hints at this.
- Sorted outputs with mixed input is reported without a prediction.

**Is it only this task?**

- **H1, letters.** At least 10 of 12 split.
- **H2, tasks of unequal difficulty.** At least 10 of 12 split.
- **H3, it is still the neck.** At most 2 of 12 strips split in each of the four strip arms
  (two digits, four digits, letters, unequal).
