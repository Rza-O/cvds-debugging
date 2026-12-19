# cvds-debugging

My solutions to the admission assignment `debugging.ipynb` for the NHL Stenden master Computer Vision & Data Science. The notebook contains four Python methods, each with a bug to find and fix.

Every exercise in [`debugging.ipynb`](debugging.ipynb) has the fixed code, its output, and an **Answer** cell below it that explains what was wrong, how I found it and how I fixed it. The notebook was restarted and run from top to bottom, so all outputs match the code.

## The four exercises

| # | Task | The bug | The fix |
|---|---|---|---|
| 1 | Return fruits by index | The fruits were stored in a **set**, which has no order, so "the fruit at index 3" had no meaning | Store them in a list (`List[str]` instead of `Set[str]`) |
| 2 | Swap x and y in an array of bounding boxes | An obvious typo (column 1 used twice), and then a hidden one: NumPy slices are **views**, so swapping columns one at a time overwrote values before they were read | Copy the array and swap all four columns at once with index lists: `swapped[:, [0, 1, 2, 3]] = coords[:, [1, 0, 3, 2]]` |
| 3 | Plot a precision-recall curve from a CSV file | `csv.reader` returns **strings**, so Matplotlib placed the values as evenly spaced labels instead of at their real positions | Convert to numbers before plotting: `.astype(float)` |
| 4 | Train a GAN on MNIST | The code assumed **every batch is full**. With `batch_size=64`, the last batch of 60,000 images holds only 32, so the number of labels didn't match the number of images. Also, the generated images were shown in the middle of an epoch | Use the real size of each batch, `real_samples.size(0)`, for the labels and the generator input; show the images when `n == len(train_loader) - 1` |

## How to run

Requires Python 3.12. I used a conda environment:

```bash
git clone https://github.com/Rza-O/cvds-debugging.git
cd cvds-debugging

conda create -n cvds python=3.12
conda activate cvds
pip install numpy matplotlib pillow torch torchvision jupyter
```

Open `debugging.ipynb` and choose *Restart and Run All*.

- Exercise 3 writes `data_file.csv`, and Exercise 4 downloads the MNIST dataset (about 63 MB) into `MNIST/`. Both are created by the notebook, so they are not stored in the repository (see `.gitignore`).
- Exercise 4 trains the GAN for 10 epochs at `batch_size=64`, the size that used to crash (`train_gan` defaults to 100 epochs). It runs on a GPU if PyTorch finds CUDA, otherwise on the CPU, which is much slower.
