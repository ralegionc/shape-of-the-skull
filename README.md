# The Shape of the Skull

Your brain has two halves, and it has to fit into a skull. Does the *shape* of the container influence how a brain is organised?

I can't test that with real brains. But I can build a small artificial one, put it in a box, and change the box. **If the box has a narrow neck in the middle, the network often splits into two separate ones, as long as it has enough neurons.**

![Networks that grew in different containers](figures/skulls_round5.png)

## The experiment

Normally, an artificial neural network doesn't live anywhere. It's just numbers. Here, every neuron has a **place** on a flat surface, and every connection is a wire with a length. **Long wires cost more.** Neurons may also swap places to save wire.

The task: it sees two handwritten digits at once and has to name both.

Then I let it learn in different containers of the same size. One is a plain strip. One is shaped like a dumbbell, two rooms with a narrow neck between them.

I wrote everything myself in plain Python with NumPy, including the learning step (**backpropagation**), which works out how each connection should change to make the error smaller.

## How do you know if it has split?

Easy: cut every wire that goes through the middle. If the network still works just as well, the halves didn't need each other.

## What I found

**With 300 neurons, the neck splits the network** in 11 of 12 tries. In the plain strip it never happened. When I cut the strip in the middle, the accuracy fell from 96% to 56%.

**Small networks stay together.** With 100 neurons or fewer, not one of them split. I'd predicted that they would.

**But was it the small network, or its small box?** Small networks had also been living in smaller boxes. So I put 100 neurons in the big box, spread over both rooms, with empty places in between. Only 1 of 12 split. Then I squeezed 300 neurons into the small box, and 8 of 12 split. So the number of neurons matters most. The box still counts, though: with 150 neurons, moving to the big box took it from 3 splits in 12 to 10.

![Small networks in a big container, and a large one in a small container](figures/skulls_round6.png)

**Small networks huddle.** When the neurons were allowed to move into the empty places, all 24 networks with 60 or 100 neurons packed themselves into one room and left the other one empty.

**A wide neck doesn't split it,** and neither does cheap wire most of the time.

**The big surprise: how they share the work.** Two rooms and two digits, so surely one room takes the left digit and the other the right? No. They share out the *answers*. One half knows, say, "the left digit is a 3" and "the right digit is a 7", and the other half knows the rest. I still don't know exactly why.

## Try it yourself

```bash
git clone https://github.com/ralegionc/shape-of-the-skull
cd shape-of-the-skull
pip install -r requirements.txt
python -m pytest -q
python run6.py
python analyze6.py
```

You don't need a graphics card. `run6.py` takes about 15 minutes with eight processor cores.

## What it can't tell you

- **This isn't a brain.** It's a very simple model with 300 neurons, and it doesn't explain why real brains have two halves.
- **The reason isn't completely clear.** The number of neurons matters, but I haven't shown why. My guess is that a large network has neurons to spare, so it can afford to separate.
- **It's one task** with very small pictures of digits.

## Finding your way around the code

| File | What it does |
|---|---|
| `skull.py` | The network, the container and the learning |
| `run5.py`, `analyze5.py` | Network size, neck width and wire price |
| `run6.py`, `analyze6.py` | Small networks in big boxes, and the other way round |
| `cut.py` | Cuts the wires in the middle |
| `answers.py` | Which half knows which answers |

Start with `skull.py`. It's a good place to see a neural network without any library hiding how it works.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) has all six rounds, and [PREDICTIONS.md](PREDICTIONS.md) has what I expected before each.
