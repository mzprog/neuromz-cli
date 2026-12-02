# Quick start

From nothing to a trained network in about five minutes: build the
`neuromz` program, then train a small classifier on the Iris flowers,
test it, ask it about one flower, save it and load it again.

This guide builds the program from source: a C11 program with no
dependencies beyond CMake and a C compiler. A package (the README's
"Packages": one archive for Linux, one zip for Windows) needs no build at
all: unpack it and run `./neuromz` where this guide writes `./build/neuromz`.
The outputs below are those of a machine without a usable GPU, where the
program computes on the CPU; with one, the device lines and the numbers
differ (`--device cpu` gives these).

## 1. Get the program

### Linux

You need CMake 3.21 or newer, a C11 compiler (GCC or Clang) and git. On
Debian or Ubuntu:

```sh
sudo apt install build-essential cmake git
git clone -b 2.0.0-dev https://github.com/mzprog/neuromz-cli.git
cd neuromz-cli
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release      # fetches the library and the protocol at pinned commits
cmake --build build -j
./build/neuromz --version
```

The first `cmake` downloads the NeuroMZ library and the protocol library
(at commits pinned in `CMakeLists.txt`), so it needs the network once.
`--version` names the program, the library and the protocol, each with
its build (git commit and date; yours will differ):

```
$ ./build/neuromz --version
neuromz-cli 2.0.0-dev (build 0a5828b 2026-12-01; library 2.0.0-dev, build 5788ea6 2026-12-01; protocol 1.0.0-dev, build 585e4e5 2026-12-01)
```

Options you do not need for this guide: `-DNMZ_OPENMP=ON` (several CPU
threads, the same results), `-DNMZ_CUDA=ON` (an NVIDIA GPU: builds the CUDA
module next to the program; needs the CUDA Toolkit). The [README](../README.md#build) lists the other build targets
(the smoke test, the datasets, the benchmarks).

### Windows

You need Visual Studio 2019 16.8 or newer (MSVC, with its C compiler),
CMake 3.21 or newer and git. In PowerShell:

```powershell
git clone -b 2.0.0-dev https://github.com/mzprog/neuromz-cli.git
cd neuromz-cli
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
.\build\Release\neuromz.exe --version
```

Visual Studio builds several configurations from one build directory, so
the configuration is chosen at build time with `--config Release` (as the
library's and the server's READMEs say); the program is then
`build\Release\neuromz.exe`. The program switches the console to UTF-8 by
itself. These commands were run on Windows 11 in a fresh clone, with the
Visual Studio 2026 Build Tools (MSVC 19.52, their CMake 4.3): the build
took 38 s, and every command below printed what this guide shows.

## 2. Train a network on Iris

The Iris data set comes with the program, in `examples/` (no download): 150
flowers, four measurements each (sepal length and width, petal length and
width, in cm) and the species. `iris_train.csv` has 120 of them,
`iris_test.csv` the other 30:

```
$ head -6 examples/iris_test.csv
# Iris flower data set (R.A. Fisher, 1936), 150 samples, 3 species.
# Source: the copy shipped with scikit-learn (identical to R's `iris` and Fisher's paper).
# Columns: sepal length, sepal width, petal length, petal width (cm), species.
# Deterministic split of iris.csv: every 5th row (rows 5, 10, ..., 150) is in iris_test.csv.
sepal_length,sepal_width,petal_length,petal_width,species
5.0,3.6,1.4,0.2,setosa
```

Lines starting with `#` are comments, the first other line is a header,
and the last column is a text label, which NeuroMZ turns into one class per
name.

All commands below are run in the `neuromz-cli` directory. On Windows write
`.\build\Release\neuromz.exe` for `./build/neuromz` and `examples\` for
`examples/`; in PowerShell `Get-Content FILE -TotalCount 6` stands for
`head -6 FILE` and `Get-Content FILE` for `cat FILE`. The outputs are from
a Linux build; a Windows build prints the same numbers. Timings (`0.0s`,
`0.1s`) vary from machine to machine.

### Create a model

Give the layer sizes: 4 inputs, 8 hidden units, 3 outputs (one per
species). NeuroMZ chooses everything else and says why:

```
$ ./build/neuromz new 4 8 3 -o iris.nmz
Input 4   4 value(s) per sample
  dense 4->8               tanh            [default] zero-centred and smooth; in small nets it trains more reliably than relu, whose units can die
  output 8->3              softmax         [default] several outputs -> class probabilities that sum to 1 (assumes one class per sample; for multi-label use N:sigmoid --loss mse)
    init layer 0 (dense)   xavier          [auto]    Glorot/Xavier: Var(W) = 2/(fan_in+fan_out), keeps tanh/sigmoid layers in their useful range
    init layer 2 (dense)   xavier          [auto]    Glorot/Xavier: Var(W) = 2/(fan_in+fan_out), keeps tanh/sigmoid layers in their useful range
  loss                     cross_entropy   [default] cross-entropy fused with softmax has the simple, stable gradient p - t
  normalize                none            [default] inputs are used as they are
  optimizer                sgd             [default] gradient descent with momentum: the textbook method
  learning rate            0.02            [default] 0.02 (x10 effective with momentum 0.9): stable for softmax+cross-entropy; 0.05 sometimes stalls
  momentum                 0.9             [default] 0.9 averages recent gradients: smoother steps and faster progress across plateaus
  schedule                 constant        [default] the same learning rate in every epoch
  batch size               32              [default] mini-batches of 32 (full batch when the dataset is smaller): stable gradients, several updates per epoch
  max epochs               5000            [default] at most 5000 passes over the data, so training always ends
  target loss              0.07            [default] stop when the average cross-entropy <= 0.07 (~93% probability on the right class); lower mostly memorises the data
  shuffle                  on              [default] visit samples in a new random order every epoch
  seed                     42              [default] same seed => same initial weights and same shuffling, every run
  device                   cpu             [auto]    no usable GPU, using the CPU
Created a network with 67 parameters.
Saved to iris.nmz
```

67 parameters: 4×8 weights + 8 biases in the hidden layer, 8×3 + 3 in the
output layer. `[default]` means NeuroMZ chose the value, `[auto]` that it
followed from another choice, `[yours]` (not seen here) that you set it.
Every value can be set: `neuromz help new`.

### Train

```
$ ./build/neuromz -m iris.nmz train examples/iris_train.csv -o iris.nmz
Training on examples/iris_train.csv: 120 samples, 4 input(s), 3 output(s)
  device: cpu [auto] no usable GPU, using the CPU
  sgd lr 0.02, momentum 0.9, batch 32, max epochs 5000, target loss 0.07, shuffle on
  (each epoch line: the whole training set re-evaluated after the epoch's updates; the live bar shows the last batch)
  epoch      1   loss 1.5431     (ppl   4.68)  train accuracy  33.3%   lr 0.02        0.0s
  epoch    250   loss 0.34155    (ppl   1.41)  train accuracy  84.2%   lr 0.02        0.0s
  epoch    500   loss 0.23601    (ppl   1.27)  train accuracy  90.0%   lr 0.02        0.1s
Converged after 593 epoch(s): loss 0.0699966 <= target 0.07, accuracy  97.5% on the training set, 0.1s
Saved to iris.nmz
```

`-m FILE` loads a model before the command, `-o FILE` saves it after.
Training stopped when the loss over the whole training set reached the
target loss (0.07). At epoch 1 the network guesses (33.3% for three
classes); after 593 passes it is right on 97.5% of the training flowers.
On a terminal you also see a live progress line; it is left out when the
output goes to a file or a pipe. The seed is fixed (42), so the same
command gives the same numbers every time on the same build.

### Test

The test set holds flowers the network has not seen:

```
$ ./build/neuromz -m iris.nmz test examples/iris_test.csv
Tested on examples/iris_test.csv: 30 samples (0.0s)
  loss 0.0561373   accuracy  96.7%
  confusion matrix (rows = true class, columns = predicted)
                     setosa versicolor  virginica
          setosa         10          0          0
      versicolor          0         10          0
       virginica          0          1          9
```

29 of 30 are right; one virginica was taken for a versicolor.

### Predict one flower

Give the four measurements:

```
$ ./build/neuromz -m iris.nmz predict 5.1 3.5 1.4 0.2
output:  setosa 0.9985  versicolor 0.0015  virginica 0.0000
predicted class: setosa (99.9%)

$ ./build/neuromz -m iris.nmz predict 6.3 2.9 5.6 1.8
output:  setosa 0.0001  versicolor 0.0310  virginica 0.9690
predicted class: virginica (96.9%)
```

The outputs are the softmax probabilities of the three classes; they sum
to 1. The number of values must match the model:

```
$ ./build/neuromz -m iris.nmz predict 5.1 3.5 1.4
error: expected 4 input value(s), got 3
```

(exit status 1; errors go to standard error).

### Save, and load again

`-o` already saved the trained model. `save` writes it under another name:

```
$ ./build/neuromz -m iris.nmz save my-iris.nmz
Saved to my-iris.nmz
```

A `.nmz` file holds the layers, the weights, the class names, the
training settings and the optimizer state (so a later `train` continues
where this one stopped). It is under 1 KB here, and the same file works on
every platform and device. `show` describes it:

```
$ ./build/neuromz -m my-iris.nmz show
Network my-iris.nmz
  input        4 (4 value(s) per sample)
  [layer 0]  dense 4->8 (xavier init)                                   40 params
  [layer 1]  activation tanh
  [layer 2]  dense 8->3 (xavier init)                                   27 params
  [layer 3]  activation softmax
  loss         cross_entropy
  parameters   67
  steps        2372 backward pass(es) so far
  optimizer    SGD velocity stored: training continues where it stopped
  training     sgd lr 0.02, momentum 0.9, batch 32, max epochs 5000, target loss 0.07, shuffle on
  classes      1=setosa 2=versicolor 3=virginica
```

(2372 steps: 593 epochs of 4 mini-batches, 32 + 32 + 32 + 24 flowers.)

Without a command, `neuromz` starts an interactive shell with the same
commands; `load` loads a model there. A shell also reads commands from a
file (`--echo` repeats each line read):

```
$ cat lesson.txt
load my-iris.nmz
predict 6.3 2.9 5.6 1.8
test examples/iris_test.csv

$ ./build/neuromz --echo < lesson.txt
> load my-iris.nmz
Loaded my-iris.nmz: 4 input(s) → 3 output(s), 67 parameters
> predict 6.3 2.9 5.6 1.8
output:  setosa 0.0001  versicolor 0.0310  virginica 0.9690
predicted class: virginica (96.9%)
> test examples/iris_test.csv
Tested on examples/iris_test.csv: 30 samples (0.0s)
  loss 0.0561373   accuracy  96.7%
  …
```

The loaded model gives the same answers as before it was saved.

PowerShell has no `<`; pipe the file in instead (or let `cmd` redirect it):

```powershell
Get-Content lesson.txt | .\build\Release\neuromz.exe --echo
cmd /c ".\build\Release\neuromz.exe --echo < lesson.txt"
```

## 3. Where next

* [README](../README.md): the beginner and advanced paths, MNIST, text
  models, Transformers, GPT-2, the GPU, and the results.
* [USING-NEUROMZ.md](USING-NEUROMZ.md): the program as a tool: data
  formats, every option of training, scripting (`--json`, exit codes,
  stable output lines) and the limitations.
* [TRACE.md](TRACE.md): look inside one training step: every number of the
  forward pass, the loss, the gradients and the update, with its formula.
* [SERVER.md](SERVER.md): run `neuromz-server` and train on another
  machine (a GPU box, say) with the same commands.
