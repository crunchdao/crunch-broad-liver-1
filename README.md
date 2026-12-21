# crunch-broad-liver-1

Tools for Part 1 of the [Metabolic Liver Disease Machine Learning Competition](https://hub.crunchdao.com/competitions/broad-liver-1), run by Crunch and the Eric and Wendy Schmidt Center at the Broad Institute:

- compute the DINOv2 embeddings and the 23 handcrafted features of your predictions, as the organizers compute the real ones;
- write the three files of a prediction;
- score your predictions on training cells, with the formulas of the two leaderboards;
- type your functions.

Using it is optional: the [competition documentation](https://docs.crunchdao.com/competitions/competitions/broad-liver/crunch-1) describes every file.

## Install

```bash
pip install crunch-broad-liver-1
```

Measuring the handcrafted features needs two more packages, `vigra` and `fastfilters`, that are not on PyPI. The rest works without them.

**On Linux** (Colab and Kaggle included), use [Crunch's builds](https://github.com/crunchdao/unofficial-wheels/tree/master/packages):

```bash
pip install --no-deps --index-url https://wheels.crunchdao.com/simple vigra==1.12.3 fastfilters==0.3.post5
pip install crunch-broad-liver-1[feature-extraction]
```

**On Mac and Windows**, use [conda](https://docs.conda.io/), with Python 3.11 to 3.13. Install the package without its extra:

```bash
conda install -c conda-forge -c ilastik-forge vigra=1.12.3 fastfilters=0.3.post5 h5py scikit-image scipy
pip install crunch-broad-liver-1
```

On Windows, the Linux way also works in [WSL](https://learn.microsoft.com/windows/wsl/install).

In a code submission from a notebook, the comment tells the platform to install the extra:

```python
import crunch_broad_liver_1  # [feature-extraction]
```

In a script, write it in `requirements.txt` instead: `crunch-broad-liver-1[feature-extraction]`.

## Read the data

How you read the data is yours to change, so this package does not do it. In the quickstarter, `crunch_tools.load_data()` gives the datasets that `train()` and `infer()` receive, and one cell shows how to cut a crop from a wells file yourself.

The package only describes these objects, to type your functions:

```python
from crunch_broad_liver_1 import Cell, CellDataset, PredictionWriter, TrainingCell


def train(dataset: CellDataset[TrainingCell], model_directory_path: str) -> None: ...


def infer(dataset: CellDataset[Cell], prediction_writer: PredictionWriter, model_directory_path: str) -> None: ...
```

A dataset of your own works with the rest of the package if it has the same attributes: subclass `CellDataset` to be told which ones are missing. Its cells can be any objects with the attributes of `Cell` or `TrainingCell`: a `NamedTuple` is a good choice, because a PyTorch `DataLoader` can stack it. `dataset.wells_directory` is where the wells files are, also in the cloud.

Cutting the crops is often slower than a training step on a GPU. `ThreadedCellDataset` reads the cells of each batch with several threads, and gives the same batches in the same order:

```python
from crunch_broad_liver_1 import ThreadedCellDataset

loader = torch.utils.data.DataLoader(ThreadedCellDataset(dataset, threads=4), batch_size=64, shuffle=True)
```

The wrapped dataset must allow reading from several threads at once: the platform's datasets do.

## Embed and measure your predictions

```python
from crunch_broad_liver_1.embedding import DinoEmbedder
from crunch_broad_liver_1.feature_extraction import FeatureExtractorPool

# images: uint16 [N, 2, 256, 256], in counts; masks: bool [N, 256, 256]
# the pool comes first: its processes must start before a model is loaded on the GPU
with FeatureExtractorPool("data/feature-models") as feature_extractor:
    embedder = DinoEmbedder("data/dinov2-small", device="cuda")

    embeddings = embedder.embed_targets(images, cell_masks)                    # [N, 2, 384]
    features = feature_extractor.measure(images, cell_masks, nucleus_masks)  # [N, 23]
```

The images and the masks are NumPy arrays, not tensors. Measuring a cell takes about a quarter of a second per process. If a process is killed, for example when the machine runs out of memory, `measure()` raises `BrokenProcessPool` instead of waiting forever. On Mac and Windows, a script must do this under `if __name__ == "__main__":`, because of the pool; a notebook does not need to.

Both directories are in the competition data, not in this package: the rules of the competition apply to them. In a code submission, use the paths that `infer()` receives, `dino_directory_path` and `feature_models_directory_path`.

## Write a prediction

In a code submission, the platform gives `infer()` a writer. To [submit predictions](https://docs.crunchdao.com/competitions/competitions/broad-liver/crunch-1#option-2-predictions) instead, write the three files with the same method:

```python
from crunch_broad_liver_1 import PredictionFilesWriter

with PredictionFilesWriter("prediction", infer_dataset) as prediction_writer:
    for cell in infer_dataset:
        prediction_writer.write(cell.cell_id, image, embedding, features)
```

The writer checks every argument and sets the pixels outside the cell to 0. It refuses images that are clearly in the wrong unit: decimal numbers must be in counts / 65535, and whole numbers must be raw counts (`uint16`). An image that only looks like it (all its values round to 0, or it only has 0 and 1) gives a warning, and a missing cell is reported at the end: the files are written anyway, so nothing is lost, but the platform refuses them until every cell is there. `infer_dataset` can be any object with `cell_ids` and `cell_mask(cell_id)`.

### Want to do it manually?

The files need no particular tool:

```python
import gzip
import io
import os
import tarfile

import pandas
import tifffile

from crunch_broad_liver_1 import FEATURE_NAMES  # or the columns of data/train/features.parquet, after cell_id

os.makedirs("prediction", exist_ok=True)

# the images, 0 outside each cell
with tarfile.open("prediction/prediction_images.tar", "w") as tar:
    for cell_id, image in my_images:  # image: uint16 [2, 256, 256], BODIPY then MitoTracker
        buffer = io.BytesIO()
        tifffile.imwrite(buffer, image)  # uncompressed TIFF, the default

        # mtime=0: the same image always gives the same bytes (gzip stores the current time otherwise)
        data = gzip.compress(buffer.getvalue(), mtime=0)

        info = tarfile.TarInfo(f"{cell_id}.tif.gz")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

# the embeddings: my_embeddings is float32 [N, 768], BODIPY then MitoTracker, in the order of cell_ids
columns = [f"{channel}_{index}" for channel in ("BODIPY", "MitoTracker") for index in range(384)]
embedding = pandas.DataFrame(my_embeddings, columns=columns)
embedding.insert(0, "cell_id", cell_ids)
embedding.to_parquet("prediction/prediction_embedding.parquet", index=False)

# the features: my_features is float64 [N, 23], in the order of FEATURE_NAMES
features = pandas.DataFrame(my_features, columns=list(FEATURE_NAMES))
features.insert(0, "cell_id", cell_ids)
features.to_parquet("prediction/prediction_features.parquet", index=False)
```

Once extracted, an image can be read back with `tifffile.imread(gzip.open(path, "rb"))`.

To submit them, add your [`Method description.md`](https://docs.crunchdao.com/competitions/competitions/broad-liver/crunch-1#method-description) to the same directory.

## Score it locally

Run a local test with `LOCAL_TEST_PERCENT` above 0, so `infer()` predicts training cells that `train()` did not see. Then, with the dataset of the training cells:

```python
from crunch_broad_liver_1 import PredictionFiles
from crunch_broad_liver_1.embedding import DinoEmbedder
from crunch_broad_liver_1.scoring import LocalScorer

prediction = PredictionFiles("prediction")
scorer = LocalScorer(train_dataset, prediction.cell_ids)

scorer.score_files(prediction).to_series()

embedder = DinoEmbedder("data/dinov2-small")
scorer.score_condition_means(embedder).to_series()  # the simplest prediction, to compare
```

The scores are close to the leaderboard's, not identical: the platform's fixed references are estimated here on your training cells, and the cells kept aside are at the top of the wells, while the leaderboards use full-height columns.

## Credits

The feature extraction code comes from the Eric and Wendy Schmidt Center at the Broad Institute.

## License

[MIT](LICENSE). It does not cover the competition data, including the two pixel classifiers.
