# The trace: every step a network computes

Textbooks give the formulas of a neural network: `z = x·W + b`,
`a = f(z)`, the loss, the chain rule, the update rule. Frameworks such as
PyTorch run them, but hide the numbers inside tensors and kernels.
Between the two are the middle steps: *this* input, multiplied by *these*
weights, gives *this* number. `neuromz trace` prints them. It runs one
sample forward and backward through a model and prints every value next
to the formula that produced it: the forward values of each layer, the
loss, every gradient of the backward pass and the weight update the
optimizer would make.

* `trace` changes nothing. It runs in evaluation mode (dropout off) and
  only previews the update.
* `step` takes the same arguments, runs one real training step (training
  mode, the update applied) and prints the same tables. With `-o FILE` it
  saves the changed model.
* Both always compute with the library's reference loops (never the fast
  kernels), so the numbers are the plain arithmetic the formulas say.

This guide walks through three small, real examples: a 2-2-1 network on
XOR, a tiny convolutional network, and one attention step of a tiny
Transformer. Then it shows the machine-readable form (`--json`).
Every output below was produced by the commands shown (cut with "…");
decimals are rounded to 4 digits in the text tables, as the program
prints them. The commands run in a directory with copies of
`examples/xor.csv` and `examples/names_en.txt`, with `neuromz` on the
`PATH`. Timings vary between machines and runs.

## 1. A 2-2-1 network on XOR

### Set up

A network with 2 inputs, 2 hidden units (tanh) and 1 output (sigmoid),
initialised with seed 1 and trained for only 100 epochs, so that it is
part of the way there:

```
$ neuromz new 2 2 1 --seed 1 -o xor.nmz
…
Created a network with 9 parameters.
Saved to xor.nmz

$ neuromz -m xor.nmz train xor.csv --epochs 100 -o xor.nmz
Training on xor.csv: 4 samples, 2 input(s), 1 output(s)
  device: cpu [auto] this library was built without CUDA, using the CPU
  sgd lr 0.5, momentum 0.9, batch 32, max epochs 100, target loss 0.001, shuffle on
  (batch 32 > 4 samples: using the full dataset as one batch)
  …
Stopped at the epoch limit (100): loss 0.0358755 > target 0.001, accuracy 100.0% on the training set, 0.0s
  hint: try more epochs (--epochs), another learning rate (--lr), more hidden units, or a looser --target-loss
Saved to xor.nmz
```

(With 2 hidden units, XOR depends on the start: seed 1 converges if
trained to the end; with the default seed 42 this network stays at 50%.)

Now trace the input (1, 0), whose XOR is 1:

```
$ neuromz -m xor.nmz trace 1 0 --target 1
```

### The forward pass

```
FORWARD PASS   input -> output

[layer 0] dense 2 → 2   (forward)
  z_j = b_j + Σ_i x_i·W_ij        x = this layer's input, W_ij = weight from input i to unit j
  z_1 = -0.9706 + 1.0000·0.9073 + 0.0000·1.0092 = -0.0633
  z_2 = -0.9226 + 1.0000·2.5974 + 0.0000·3.1911 = 1.6748

[layer 1] activation tanh   (forward)
  a = tanh(z)
  a_1 = tanh(-0.0633) = -0.0633
  a_2 = tanh(1.6748) = 0.9322

[layer 2] dense 2 → 1   (forward)
  z_j = b_j + Σ_i x_i·W_ij        x = this layer's input, W_ij = weight from input i to unit j
  z_1 = -1.3399 + (-0.0633)·(-2.4209) + 0.9322·2.7485 = 1.3754

[layer 3] activation sigmoid   (forward)
  a = σ(z) = 1/(1+e^−z)
  a_1 = σ(1.3754) = 0.7983
```

NeuroMZ numbers the layers as the library holds them: a dense layer
(the weighted sum) and its activation are two layers. So "2 → 2 → 1"
is four layers here: dense, tanh, dense, sigmoid.

* **z** is the weighted sum of a dense layer: its bias plus each input
  times its weight. `W_ij` is the weight from input `i` to unit `j`. In
  layer 0 the input is (1, 0), so the second term is always 0: only the
  weights from input 1 count for this sample.
* **a** is the activation of z. Hidden unit 1 sits near 0
  (`tanh(-0.0633) = -0.0633`: tanh is almost the identity near 0), hidden
  unit 2 near its top (`tanh(1.6748) = 0.9322`).
* The output layer combines the two: by hand,
  `-1.3399 + (-0.0633)·(-2.4209) + 0.9322·2.7485 = -1.3399 + 0.1532 + 2.5622
  = 1.3755`. The trace prints 1.3754 because it sums the unrounded values
  (1.37544453 in the JSON form below).
* The sigmoid squashes it into (0, 1): `e^−1.3754 = 0.2527`, and
  `1/(1 + 0.2527) = 0.7983`. The network says 0.80 where the target is 1.

### The loss

```
LOSS  (mse)
  L = ½ Σ_k (y_k − t_k)²       y = network output, t = target
  (y_1 − t_1)² = (0.7983 − 1.0000)² = 0.0407
  L = ½ · 0.0407 = 0.0203
```

The default loss of a sigmoid output is half the squared error. `y` is
the output, `t` the target given with `--target`.

### The backward pass

The backward pass goes from the loss to the input and computes every
gradient before anything changes:

```
BACKWARD PASS   output -> input: every gradient is computed first

[loss] mse   (backward)
  ∂L/∂y_k = (y_k − t_k) / B        B = batch size = 1
  ∂L/∂y_1 = 0.7983 − 1.0000 = -0.2017

[layer 3] activation sigmoid   (backward)
  δ_j = ∂L/∂a_j · f'(z_j)        f'(z) = σ(z)·(1 − σ(z)) = a·(1 − a)
  f'(z_1) = 0.7983·(1 − 0.7983) = 0.1610
  δ_1 = -0.2017 · 0.1610 = -0.0325

[layer 2] dense 2 → 1   (backward)
  δ = ∂L/∂z (from the layer above): -0.0325
  ∂L/∂W_ij = x_i · δ_j        e.g. ∂L/∂W_11 = -0.0633 · (-0.0325) = 0.0021
                j=1
  i=1        0.0021
  i=2       -0.0303
  ∂L/∂b_j = δ_j: -0.0325
  ∂L/∂x_i = Σ_j W_ij · δ_j        (passed down: it is ∂L/∂a of the layer below)
  ∂L/∂x_1 = (-2.4209)·(-0.0325) = 0.0787
  ∂L/∂x_2 = 2.7485·(-0.0325) = -0.0893

[layer 1] activation tanh   (backward)
  δ_j = ∂L/∂a_j · f'(z_j)        f'(z) = 1 − tanh²(z) = 1 − a²
  f'(z_1) = 1 − (-0.0633)² = 0.9960
  δ_1 = 0.0787 · 0.9960 = 0.0783
  f'(z_2) = 1 − 0.9322² = 0.1310
  δ_2 = -0.0893 · 0.1310 = -0.0117

[layer 0] dense 2 → 2   (backward)
  δ = ∂L/∂z (from the layer above): 0.0783 -0.0117
  ∂L/∂W_ij = x_i · δ_j        e.g. ∂L/∂W_11 = 1.0000 · 0.0783 = 0.0783
                j=1        j=2
  i=1        0.0783    -0.0117
  i=2        0.0000     0.0000
  ∂L/∂b_j = δ_j: 0.0783 -0.0117
  ∂L/∂x_i = Σ_j W_ij · δ_j        (passed down: it is ∂L/∂a of the layer below; here: of the input)
  ∂L/∂x_1 = 0.9073·0.0783 + 2.5974·(-0.0117) = 0.0407
  ∂L/∂x_2 = 1.0092·0.0783 + 3.1911·(-0.0117) = 0.0417
```

Read it from the top:

* **The loss gradient** `∂L/∂y = y − t = -0.2017` (divided by the batch
  size B, 1 for one sample). Negative: the output should grow.
* **An activation layer** multiplies the gradient that arrives by the
  derivative of its function at z. The result is **δ = ∂L/∂z**. For the
  sigmoid `f'(z) = a·(1 − a) = 0.1610`, so `δ = -0.2017 · 0.1610 = -0.0325`.
* **A dense layer** turns δ into three things: the weight gradients
  `∂L/∂W_ij = x_i · δ_j` (a table with one row per input i and one column
  per unit j), the bias gradients `∂L/∂b_j = δ_j`, and the gradient it
  passes down, `∂L/∂x_i = Σ_j W_ij · δ_j`. That last one is `∂L/∂a` of the
  layer below: the chain rule, one layer at a time.
* **tanh** shows why hidden unit 2 learns slowly. Its output is 0.9322,
  so `f'(z_2) = 1 − 0.9322² = 0.1310`: only 13% of the gradient gets
  through (by hand, `0.9322² = 0.8690`, `1 − 0.8690 = 0.1310`, and
  `-0.0893 · 0.1310 = -0.0117`). Unit 1, near 0, passes 99.6%.
* In layer 0 the row `i=2` is all zeros: input 2 was 0, and
  `∂L/∂W_2j = x_2 · δ_j = 0`. A weight whose input was 0 gets no gradient
  from this sample.
* `∂L/∂x` of layer 0 is the gradient with respect to the input itself. It
  is shown, but there is nothing to update there.

### The update

```
WEIGHT UPDATE (preview only: not applied; use `step`)   η = 0.5, μ = 0.9
  v ← μ·v − η·∂L/∂w        w ← w + v

[layer 0] dense W  (4 values)
  4 values: mean |Δ| = 0.0136, max |Δ| = 0.0194 at [2,1]
         i,j        w old        ∂L/∂w        v old    v new = Δ        w new
         1,1       0.9073       0.0783       0.0560       0.0112       0.9185
         1,2       2.5974      -0.0117       0.0084       0.0135       2.6108
         2,1       1.0092       0.0000      -0.0216      -0.0194       0.9898
         2,2       3.1911       0.0000       0.0114       0.0103       3.2014

[layer 0] dense b  (2 values)
  2 values: mean |Δ| = 0.0450, max |Δ| = 0.0777 at [1]
           j        w old        ∂L/∂w        v old    v new = Δ        w new
           1      -0.9706       0.0783      -0.0428      -0.0777      -1.0483
           2      -0.9226      -0.0117      -0.0202      -0.0124      -0.9349
…
Loss 0.0203498. Nothing was changed; run `step` with the same arguments to apply this update.
```

The optimizer is SGD with momentum (the default for this network):
η = 0.5 is the learning rate, μ = 0.9 the momentum. The velocity `v` is a
running sum of past steps. Each parameter gets one row: its value, its
gradient, its old velocity, the new velocity (which is the change Δ) and
the new value. By hand, for the bias of hidden unit 1:
`v new = 0.9·(-0.0428) − 0.5·0.0783 = -0.0385 − 0.0392 = -0.0777`, and
`w new = -0.9706 + (-0.0777) = -1.0483`.

The old velocities are not zero: the model file keeps the optimizer's
state from the 100 epochs of training, and the preview continues from
it. That is also why weight (2,1) moves (Δ = -0.0194) although its
gradient for this sample is 0: momentum carries the earlier steps on.

Each table starts with a summary line (how many values, the mean and the
largest |Δ|). A matrix of more than 8 values lists only the 8 that move
most; `--full` lists all of them.

### Apply it with `step`

`step` takes the same arguments, prints the same tables (headed
`STEP for one sample`, and `WEIGHT UPDATE` without "preview") and
applies the update:

```
$ neuromz -m xor.nmz step 1 0 --target 1 -o xor-step.nmz
STEP for one sample: every value of the forward and backward pass
…
Weights updated (training step 101). Loss before the step: 0.0203498
Saved to xor-step.nmz

$ neuromz -m xor-step.nmz trace 1 0 --target 1
…
LOSS  (mse)
  L = ½ Σ_k (y_k − t_k)²       y = network output, t = target
  (y_1 − t_1)² = (0.8209 − 1.0000)² = 0.0321
  L = ½ · 0.0321 = 0.0160
…
```

After one step on this sample the output rose from 0.7983 to 0.8209 and
the loss fell from 0.0203 to 0.0160. (Training step 101: the model had
made 100 steps, one per epoch, since the 4 samples fit in one batch.)

## 2. A convolution

### A tiny image data set

Ten 5×5 black-and-white images: a vertical or a horizontal line, at each
of the five positions. One row per image: the 25 pixels row by row, then
the label:

```
$ cat lines.csv
p00,p01,p02,p03,p04,p10,p11,p12,p13,p14,p20,p21,p22,p23,p24,p30,p31,p32,p33,p34,p40,p41,p42,p43,p44,line
1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,vertical
1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,horizontal
0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,vertical
…
0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,horizontal
```

A network with one convolution (2 filters of 3×3, relu) and a softmax
output, on 1×5×5 inputs. `--normalize none` keeps the pixels as they are
(the default for image inputs is a z-score, which would make the numbers
below less readable):

```
$ neuromz new 1x5x5 conv:2:3:relu 2:softmax --normalize none --lr 0.01 --epochs 300 --seed 1 -o lines.nmz
Input 1x5x5   1 channel(s) of 5x5 per sample
  conv 1x5x5->2x3x3        2x 3x3 relu     [yours]   max(0,z): cheap and does not saturate for z > 0 (units can die)
  flatten 2x3x3->18                        [auto]    dense layers need a flat vector: the maps are laid out in one row
  output 18->2             softmax         [yours]   probabilities over classes that sum to 1
…
Created a network with 58 parameters.

$ neuromz -m lines.nmz train lines.csv -o lines.nmz
…
Converged after 87 epoch(s): loss 0.0695926 <= target 0.07, accuracy 100.0% on the training set, 0.2s
Saved to lines.nmz
```

A 3×3 filter slides over the 5×5 image without padding: 3×3 output
positions per filter, so the conv layer gives 2 maps of 3×3 = 18 values.
58 parameters: 2·9 + 2 in the convolution, 18·2 + 2 in the output.

Sample 3 is a vertical line in the second column:

```
$ neuromz -m lines.nmz trace --sample 3 --data lines.csv
TRACE for one sample: every value of the forward and backward pass
(sample 3 of lines.csv)
```

With `--sample N --data FILE` the sample's own label is the target.

### The convolution, forward

```
[layer 0] conv2d 1x5x5 → 2x3x3   (forward)   2 filters 3x3, stride 1, pad 0
  z[f,y,x] = b[f] + Σ_c Σ_ky Σ_kx x[c, y·s+ky−p, x·s+kx−p] · W[f,c,ky,kx]
  in focus: filter 1, output position y=1, x=2, where this filter responds most  (choose another with --at F,Y,X)
  channel 1: rows 1..3, cols 2..4 of the input
    input patch x                 kernel W                      x · W (element-wise)
        1.000        0        0      -0.081   -0.496    0.678      -0.081        0        0
        1.000        0        0       0.160   -0.897    0.834       0.160        0        0
        1.000        0        0       0.666   -0.558   -0.011       0.666        0        0
    Σ of the products = 0.7451
  z = 0.7451 (all 1 channel) + b = 0.7451 + -0.1055 = 0.6396

[layer 1] activation relu   (forward)   applied to all 18 values of the 2x3x3 maps
  in focus [c=1,y=1,x=2]: a = relu(0.6396) = 0.6396      (12 of 18 values are 0 after relu)

[layer 2] flatten 2x3x3 → 18   (forward)   the same numbers in one row: index = c·9 + y·3 + x
```

* A conv layer computes one number per filter `f` and output position
  `(y, x)`: the bias plus the sum, over the channels `c` and the kernel's
  rows `ky` and columns `kx`, of input pixel times weight. `s` is the
  stride (1) and `p` the padding (0).
* A whole layer is too much to print, so the trace **focuses on one
  output position**: by default the position where filter 1's output is
  largest. Positions are counted from 1. `--at F,Y,X` chooses another
  (`--at 2,1,1` shows filter 2 at the top left).
* At that position the trace prints the **receptive field**: the input
  patch the filter sees (rows 1..3, columns 2..4), the kernel, their
  element-wise products, and the sum. The patch's left column is the
  line, so only the kernel's left column counts:
  `-0.081 + 0.160 + 0.666 = 0.745`, plus the bias `-0.1055` gives
  `z = 0.6396`.
* Filter 1's middle column is negative and its outer columns mostly
  positive: it responds to a vertical line beside its centre, not on it.
  In this image the line (column 2) is in the left column of the window
  at x=2, in its middle at x=1 (z < 0) and outside it at x=3 (z = b < 0).
* relu is applied to all 18 values; the trace shows the focused one and
  counts the zeros (12 of 18: most positions do not respond).
* flatten changes no number, only the shape; its formula gives the index
  of value `(c, y, x)` in the row (counted from 0 there).

The dense output layer and the softmax follow, as in section 1. A dense
layer with many inputs shows its first terms and sums the rest:

```
[layer 3] dense 18 → 2   (forward)
  z_1 = -1.0087 + 0.0000·0.3789 + 0.6396·1.0160 + 0.0000·0.9662 + 0.0000·0.5999 + 0.6396·0.4326 + 0.0000·0.8856 + [12 more terms = 3.9339] = 3.8517
  …
[layer 4] activation softmax   (forward)
  a_k = e^(z_k) / Σ_j e^(z_j)   (computed as e^(z_k − m) with m = max z = 3.8517, for stability)
  Σ_j e^(z_j − m) = 1.0030
  a_1 = e^(3.8517 − 3.8517) / 1.0030 = 1.0000 / 1.0030 = 0.9970
  a_2 = e^(-1.9422 − 3.8517) / 1.0030 = 0.0030 / 1.0030 = 0.0030

LOSS  (cross_entropy)
  L = −Σ_k t_k·log(p_k)       p = softmax output, t = target (one-hot)
  −t_1·log(p_1) = −1.0000·log(0.9970) = 0.0030
  L = 0.0030
```

The softmax subtracts the largest z before `e^z` (the same result, without
overflow). The loss is cross-entropy: minus the log of the probability of
the right class (class 1, "vertical").

### The convolution, backward

```
[loss] softmax + cross-entropy, combined   (backward)
  δ_k = ∂L/∂z_k = p_k − t_k        (the softmax layer's own backward step is folded in here)
  δ_1 = 0.9970 − 1.0000 = -0.0030
  δ_2 = 0.0030 − 0.0000 = 0.0030
…
[layer 1] activation relu   (backward)   δ = ∂L/∂a · f'(z), element-wise
  in focus [c=1,y=1,x=2]: -0.0047 · 1.0000 = -0.0047

[layer 0] conv2d   (backward)   in focus: filter 1, y=1, x=2, δ = ∂L/∂z = -0.0047
  this position's share of ∂L/∂W[f] is δ · patch (channel 1 shown):
    input patch x                 δ · x                       
        1.000        0        0      -0.005        0        0
        1.000        0        0      -0.005        0        0
        1.000        0        0      -0.005        0        0
  and it sends δ · W[f] back to the same patch of the input (∂L/∂x, channel 1):
    kernel W                      δ · W                       
       -0.081   -0.496    0.678     3.8e-04    0.002   -0.003
        0.160   -0.897    0.834    -7.5e-04    0.004   -0.004
        0.666   -0.558   -0.011      -0.003    0.003  5.2e-05
  summed over all 9 output positions:
    ∂L/∂b[1] = Σ δ = -0.0124
    ∂L/∂W[1] (channel 1):
       -0.012        0        0
       -0.012        0        0
       -0.012        0        0
    ∂L/∂x: 15 of 25 input values received a gradient (the input image: nothing to update there)
```

* With softmax and cross-entropy together, the gradient at the output is
  simply `δ = p − t`; the trace says that the softmax's own backward step
  is folded into it.
* relu passes the gradient where `z > 0` (`f'(z) = 1`) and blocks it
  elsewhere. The focused value -0.0047 is `∂L/∂x_2` of the dense layer
  above: index 1 in the flat row (counted from 0) is `(c=1, y=1, x=2)`.
* A filter's weights are used at every output position, so their
  gradient is a **sum over positions**. The trace shows one position's
  share (`δ · patch`) and what it sends back to the input (`δ · W`), then
  the totals.
* The totals can be checked by hand. Filter 1 fired (z > 0) only where
  the line was in the left column of its window: the three positions of
  output column 2. Everywhere else relu set δ to 0. At those three
  positions the patch's left column is all ones and the rest zeros. So
  each weight of the kernel's left column gets the sum of the three δ,
  which is also `∂L/∂b[1] = -0.0124`, and the other weights get 0.
* Those three positions cover input columns 2..4 of all five rows: the
  15 input values that received a gradient.

The update preview then uses Adam (the default optimizer for conv
nets) and shows its internal state per weight:

```
WEIGHT UPDATE (preview only: not applied; use `step`)
  Adam step t = 88   η = 0.01, β1 = 0.9, β2 = 0.999, ε = 1e-08
  m ← β1·m + (1−β1)·g      v ← β2·v + (1−β2)·g²
  m̂ = m/(1−β1^t)   v̂ = v/(1−β2^t)   Δ = −η·m̂/(√v̂ + ε)
…
[layer 3] dense b  (2 values)
  2 values: mean |Δ| = 0.0095, max |Δ| = 0.0095 at [2]
       index      w old       grad          m          v      m_hat      v_hat      delta      w new
           1     -1.009     -0.003      0.054    2.7e-04      0.054      0.003     -0.010     -1.018
           2      1.009      0.003     -0.054    2.7e-04     -0.054      0.003      0.010      1.018
```

`m` and `v` are Adam's running averages of the gradient and of its
square, `m̂` and `v̂` the same corrected for their start at zero. At step
t = 88, `1 − 0.9^88` is almost 1, so `m̂ = m`; `1 − 0.999^88 = 0.084`, so
`v̂ = 2.7e-04 / 0.084 ≈ 0.0032`. Then `Δ = −0.01 · 0.054 / √0.0032 ≈
−0.0095`. Note that Δ here does not follow this sample's gradient
(-0.003): Adam's `m` remembers the earlier batches, which pushed the
other way.

## 3. One attention step

### A tiny Transformer

A decoder-only Transformer on names: character embeddings of 16 numbers,
learned positions for a context of 16 characters, one block with 2
attention heads, a final LayerNorm and an output tied to the embedding.
Trained for one epoch (with a short warm-up and a higher rate, so that one
epoch teaches it something):

```
$ neuromz new text embed:16 pos:learned:16 block:heads=2 ln vocab:tied --data names_en.txt --seed 1 -o tf.nmz
…
Transformer: context 16 characters, 1 block(s) x 2 heads of 8, 4469 parameters (the output shares the embedding)
Created a network with 4469 parameters.
Saved to tf.nmz

$ neuromz -m tf.nmz train names_en.txt --epochs 1 --warmup 8 --lr 0.01 -o tf.nmz
Training on names_en.txt: 2257 samples, 16 input(s), 53 output(s)
  …
  epoch      1   loss 2.5944     (ppl  13.39)  val 2.6199    (ppl  13.73) *  val accuracy  20.8%  clipped 1   lr 0.000108    2.5s
Finished 1 epoch(s): loss 2.59444, accuracy  21.5% on the training set, 2.6s
  validation (last 10% of the data): loss 2.61986, perplexity 13.734, accuracy 20.8%
Saved to tf.nmz
```

A perplexity of 13.7 means the model is about as unsure as a uniform
choice among 14 of the 53 characters: it has learned something, not
much. That is enough to show the mechanism.

### `trace --text`

```
$ neuromz -m tf.nmz trace --text "Annabelle"
TRACE of one sequence (8 positions) through a Transformer: attention step by step

input : A n n a b e l l
target: n n a b e l l e
(the target is the input shifted by one character: every position predicts the next one, at once)
```

The input is the text without its last character; every position
predicts the next one. The trace follows one position through one head.

**Embedding and position.** Each character becomes a vector: what it is
(`e`, a row of the embedding table) plus where it is (`p`, a row of the
position table):

```
EMBEDDING + POSITION   x_t = e_t + p_t: what the character is, plus where it is
  e_t = W_emb[id_t] (16 numbers);  p_t = learned row t of P
  t=0   A  e = [-0.385, -0.053, 0.047, -0.016, ...]   p = [-0.043, 0.092, -0.005, -0.062, ...]
  t=1   n  e = [0.149, -0.017, 0.354, 0.171, ...]   p = [-0.040, 0.071, 0.039, -0.004, ...]
  t=2   n  e = [0.149, -0.017, 0.354, 0.171, ...]   p = [-0.106, 0.050, 0.083, -0.084, ...]
  …
```

The two `n` at t = 1 and 2 have the same `e`; only `p` tells them apart.

**Query, keys, scores, weights.** By default the trace takes the last
position and the head with the largest single weight there (`--pos`,
`--layer`, `--head` choose others):

```
ATTENTION AT ONE POSITION   layer 1 of 1, head 2 of 2 (--layer, --head, --pos)
  query position 7 = 'l' (the model has read up to here and predicts the next character)
  q = x·W_q + b_q   (8 numbers per head; head 2's part):  q = [-0.930, 0.375, 1.497, 0.675, 0.945, 1.541, 0.872, 0.118]

  for every position j <= 7:  score s_j = q·k_j / √8 = q·k_j / 2.828,  weight a_j = e^s_j / Σ e^s_i

     j  char  k_j (first 3)                     score s_j   weight a_j
     0  A     [-1.826, 0.348, -0.365, ...]         1.634      0.421  █████████████  <- largest
     1  n     [-0.567, -1.230, -0.587, ...]       -0.311      0.060  ██
     2  n     [-0.510, -1.218, -0.606, ...]       -0.045      0.078  ██
     3  a     [0.627, -0.680, 0.390, ...]         -0.216      0.066  ██
     4  b     [-0.488, 0.785, -0.923, ...]        -0.786      0.037  █
     5  e     [0.734, -0.178, 0.988, ...]          0.820      0.186  ██████
     6  l     [1.087, -0.415, 1.061, ...]         -0.071      0.076  ██
     7  l     [0.902, -0.629, 0.845, ...]         -0.099      0.074  ██

  why 'A' at 0: q·k = Σ q_d·k_d = 4.621; the largest terms: d=1: -0.930·-1.826 = 1.698, d=5: 0.945·1.364 = 1.289, d=7: 0.872·1.423 = 1.241
```

* Each position's vector (after the block's LayerNorm) is projected three
  ways: a query `q` ("what am I looking for"), a key `k` ("what do I
  offer") and a value `v` ("what do I pass on"), split into heads of 8
  numbers.
* The score of position j is the dot product `q·k_j` divided by √8 (the
  head size). Check the winner: `4.621 / 2.828 = 1.634`.
* The softmax turns the scores into weights that sum to 1. Here head 2
  puts 42% of its attention on the first character, 'A', and 19% on 'e'.
* Only positions `j ≤ 7` exist for this query: a position may not look at
  the future (the causal mask). At an earlier position the masked ones
  are listed: `--pos 3` prints
  `4..7    masked: bell -> score -∞, weight 0 (a position may not look at the future)`.
* "why 'A'" lists the largest terms of the dot product: which of the 8
  dimensions made the score.

**The weighted sum.** The head's output is the values mixed by those
weights:

```
  context c = Σ_j a_j·v_j  (the values, mixed by the weights) = [-0.393, 0.471, 0.590, -0.263, 0.425, 1.498, -0.081, -1.155]
  the largest contributions a_j·v_j:
    0.421 · v_0 = [-0.567, 0.357, 0.440, -0.117, ...]   (A)
    0.186 · v_5 = [0.315, 0.005, 0.123, -0.084, ...]   (e)
    0.078 · v_2 = [-0.056, 0.082, -0.036, -0.054, ...]   (n)
```

The trace goes on with the other heads at the same position, a heatmap
of the head over all positions, what each head attends to on this text,
the residual stream, the prediction and the gradient path:

```
ALL HEADS OF LAYER 1 AT POSITION 7   the three positions each head weighs most
  head 1:   'n'@2 0.381   'n'@1 0.361   'l'@6 0.067
  head 2:   'A'@0 0.421   'e'@5 0.186   'n'@2 0.078
…
THE RESIDUAL STREAM AT POSITION 7
  each block adds to the vector it receives (the residual stream): h = x + attn, y = h + ffn

  block         |x|    +|attn|      |h|     +|ffn|      |y|   cos(x,y)   attn share
  1           0.851      3.085    3.338      8.450   10.812      0.421          27%
  (|.| = length of the vector; cos(x,y) near 1 = the block only nudged its direction)

THE PREDICTION   softmax of the output at that position
  'a'  0.179  █████
  '⏎'  0.145  ████
  'e'  0.144  ████   <- the actual next character
  'i'  0.125  ████
  'n'  0.075  ██
  L = mean over the 8 positions of -log p(target) = 2.7301   (perplexity 15.3339)
…
```

* The block adds what attention and the feed-forward net compute to the
  vector it receives; it never replaces it. The table gives the lengths
  of the vector before (`|x|`), of what attention adds, after attention
  (`|h|`), of what the feed-forward net adds, and after the block (`|y|`).
* The prediction is the softmax at the focused position. After "Annabell"
  the model gives 'a' 18%, the end of the name (⏎) 15% and the right 'e'
  14%. The loss L is the mean over all 8 positions.

The trace ends with the gradient clipping decision and the AdamW update
preview, one table per parameter (`global gradient norm … = 2.3801 > clip
1.0000 -> every gradient x 0.4201`, then `λ = 0.1` weight decay on weight
matrices and `λ = 0` on biases, LayerNorm, embeddings and positions). Its
η is the learning rate stored in the model (0.001, the default):
`--lr 0.01 --warmup 8` given to `train` applied to that run only.

### `show attention`

`trace` looks at one text. `show attention` runs a longer text through
the model in windows of the context length, draws a heatmap of one head
and measures, for every head, what kind of earlier position it attends
to, against what uniform attention would give:

```
$ neuromz -m tf.nmz show attention --data names_en.txt --chars 2000
Attention over 2000 characters of names_en.txt (125 windows of up to 16 positions, evaluation mode, 0.0s)

HEATMAP   layer 1, head 1, the first window
  rows = query positions (the character being read), columns = key positions it may look at;
  ' ' = 0 ... '@' = 1.000 (the largest weight shown); right of the diagonal is masked (the future)

           0         1     
           Janice⏎Shena⏎Vi⏎
     0 J   @               
     1 a   *-              
     2 n   =:-             
     3 i   --.:            
     4 c   - .:-           
     5 e   ..:..=          
     6 ⏎         @         
     7 S   -  .-. :        
…
    12 ⏎         +     =   
…
WHAT EACH HEAD ATTENDS TO   measured over the whole text
…
  layer 1 head 1  itself: 26% (uniform 13%)
                  span 4.7 positions, top weight 0.41 on average
  layer 1 head 2  itself: 23% (uniform 13%)
                  span 4.5 positions, top weight 0.44 on average
```

* In the heatmap each row is a query position, each column a key
  position; denser characters are larger weights (`@` the largest). Row 6
  (the end of "Janice") puts all its weight on itself; row 12 (the end of
  "Shena") looks at itself and at the earlier end-of-name at position 6.
* "itself: 26% (uniform 13%)": over the 2000 characters, head 1 puts 26%
  of its attention on the query's own position, where spreading evenly
  over the visible positions would put 13%. The label is the kind of
  position with the largest excess over uniform. "span" is e^entropy:
  the number of positions the head effectively looks at.
* After one epoch both heads are weak "look at yourself" heads. A model
  trained longer develops sharper patterns (the README's
  [What the heads learned](../README.md#what-the-heads-learned) shows
  previous-character heads in a model trained on a book).

## 4. The trace as data: `--json`

`--json FILE` writes the raw trace events, one JSON object per line, in
addition to the printed trace:

```
$ neuromz -m xor.nmz trace 1 0 --target 1 --json xor-trace.jsonl
…
(14 trace events written to xor-trace.jsonl, one JSON object per line)
```

These are the events the library emits while it computes (its trace
system, library DESIGN §4); the printed tables are made from them. The
14 events of the XOR trace: 4 forward (one per layer), 1 loss, 5
backward (the loss and the 4 layers, top down) and 4 update events (W
and b of both dense layers). The loss event:

```json
{"step":101,"phase":"loss","layer":-1,"time_step":-1,"type":"loss","detail":"mse","scalars":{"L":0.0203498438},"items":{"y":{"shape":[1,1],"data":[0.798258364]},"t":{"shape":[1,1],"data":[1]}}}
```

and an update event:

```json
{"step":101,"phase":"update","layer":0,"time_step":-1,"type":"dense","detail":"W","scalars":{"lr":0.5,"momentum":0.899999976},"items":{"value":{"shape":[2,2],"data":[0.907292604,2.59739137,1.00918245,3.1911397]},"grad":{"shape":[2,2],"data":[0.0783386827,-0.0117002968,0,0]},"velocity_prev":{"shape":[2,2],"data":[0.0560060702,0.00844648108,-0.0215612799,0.0114304647]},"delta":{"shape":[2,2],"data":[0.01123612,0.0134519814,-0.0194051508,0.010287418]}}}
```

| field | meaning |
|---|---|
| `step` | the pass number; all events of one forward, backward and update pass share it |
| `phase` | `forward`, `loss`, `backward` or `update` |
| `layer` | the layer index; -1 for the loss (and for the input normalization and gradient clipping) |
| `time_step` | the step of a sequence for a recurrent layer's per-step events, else -1 |
| `type` | the layer type: `dense`, `activation`, `conv2d`, `attention`, `loss`, … |
| `detail` | the activation (`tanh`), the loss (`mse`, `softmax+cross_entropy`), the parameter of an update (`W`, `b`), the part of a block (`ln1`, `attn`, `ffn`) |
| `scalars` | named numbers: `L` for the loss, `lr` and `momentum` (or Adam's `beta1`, `beta2`, `epsilon`, `t`) for an update, `stride` and `pad` for a convolution, `heads` and `head_dim` for attention |
| `items` | named tensors, each with its `shape` and its `data` (row-major, full float precision) |

The item names are a fixed vocabulary per event: a dense forward event
has `x`, `W`, `b`, `z`; an activation `z`, `a` (backward: `dL/da`,
`f'(z)`, `dL/dz`); a conv2d forward `x`, `W`, `b`, `z`; an attention
forward `x`, `W_qkv`, `q`, `k`, `v`, `scores`, `weights`, `context`,
`W_o`, `y`; an SGD update `value`, `grad`, `velocity_prev`, `delta`. The
full table is in the library's DESIGN §4.2. The first dimension of the data
tensors (`x`, `z`, `a`, `y`, `t`, the gradients of those) is the batch (1
for a trace); weights have their own shape. Unlike the printed tables, the JSON
holds every value in full precision, ready for a plotting script.

## Options and limits

| option | what it does |
|---|---|
| `X1 ... Xn --target T...` | the sample and its target; a class name works as the target (`--target setosa`) |
| `--sample N [--data SPEC]` | sample N of a data file; its label is the target. Without `--data` it is the MNIST test set (`mnist:test`) |
| `--text TEXT` | a text for a text model: the input is TEXT without its last character, the target TEXT shifted by one |
| `--full` | every row, channel and weight instead of the largest 8 |
| `--at F,Y,X` | the focused filter and output position of conv and pool layers (from 1) |
| `--unit J` | the hidden unit of a recurrent layer shown in full arithmetic |
| `--layer N`, `--head H`, `--pos P` | a Transformer's layer, head and query position (`--pos` from 0); `--layer` also picks the recurrent layer of a stacked model |
| `--json FILE` | the raw events, one JSON line each |
| `--ascii` (before the command) | ASCII instead of Greek letters and symbols (`delta_j = dL/da_j * f'(z_j)`) |

* A trace is one sample. Training averages the gradients of a whole
  mini-batch, so a training step is not the step of one sample (except
  with a batch of 1, or a data set of one batch, as XOR above).
* The text tables round to 4 digits (small numbers in the `e` form);
  verify by hand with the rounded numbers and expect the last digit to
  differ now and then. `--json` has the exact values.
* Recurrent models (`rnn`, `lstm`, `gru`) are traced through time, unit by
  unit, with the gradient that flows back through the steps: the
  [README's text section](../README.md#trace-a-sequence-recurrence-and-bptt-step-by-step)
  shows it.
* A trace runs locally, or on a server in remote mode: the server computes
  and sends the library's events, and the program prints the same views
  (`step` runs locally only).
* `gradcheck` (same arguments) compares every gradient of the backward
  pass with a numerical difference quotient: a way to check the math
  rather than read it.
