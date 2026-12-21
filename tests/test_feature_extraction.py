"""The feature code must never change its results: the real cells were measured with it."""

import multiprocessing
import os
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pytest
from conftest import disk

from crunch_broad_liver_1 import CROP_SIZE, FEATURE_NAMES
from crunch_broad_liver_1._interface import BoolArray, CountArray

pytest.importorskip("vigra", reason="needs vigra and fastfilters (Linux only)")
pytest.importorskip("fastfilters", reason="needs vigra and fastfilters (Linux only)")

import h5py  # noqa: E402
import vigra  # noqa: E402

from crunch_broad_liver_1.feature_extraction import FeatureExtractor, FeatureExtractorPool  # noqa: E402

# the classifiers of the competition data, which are not in this repository: see MAINTAINING.md
REAL_MODELS = Path(__file__).parent.parent / "data" / "feature-models"

# measured with the notebook's code, which measured the real cells
EXPECTED = {
    "Unmix_BODIPY_Cyto_Mean": 276.2586669921875,
    "Unmix_LD_AreaFractionCyto": 0.03579676674364896,
    "Thr_BODIPY_BrightAreaFrac_Cyto": 0.06329387990762125,
    "Thr_LD_MeanArea_um2": 11.644297406166073,
    "LD_Area_um2_p90": 10.79172357880316,
    "Unmix_LD_LargeAreaFraction": 0.817658349328215,
    "LD_CountPer100um2Cyto": 0.5739311846001238,
    "Thr_LD_Count": 7.0,
    "NucLipid_AreaFrac": 0.032300593276203035,
    "Cytoplasm_MitoTracker_Intensity_MeanIntensity": 0.03751596808433533,
    "Mito_CV_cyto": 0.7159625887870789,
    "Cytoplasm_MitoTracker_Granularity_1": 95.91743183523836,
    "Cytoplasm_MitoTracker_Granularity_2": 2.4136244879365187,
    "Cytoplasm_MitoTracker_Granularity_3": 0.08197458058827518,
    "Cytoplasm_MitoTracker_Granularity_4": 0.0,
    "Cell_MitoTracker_Intensity_MassDisplacement": 0.33268456354764037,
    "v2_Mito_AreaFractionCyto": 0.3240473441108545,
    "v2_Mito_FragmentCountPer100um2Cyto": 5.0833904921725255,
    "v2_Mito_FragmentArea_um2_mean": 7.051845894847562,
    "v2_Mito_LargestFragmentShare": 0.024360781155627138,
    "v2_Mito_SkeletonLengthPerFragment_um": 4.8283600511290325,
    "v2_Mito_BranchPerFragment": 0.0,
    "v2_Mito_Elongation_mean": 4.058125238716446,
}


def make_cell() -> tuple[CountArray, BoolArray, BoolArray]:
    """A round cell with droplets of several sizes, two of them touching, and wavy mitochondria."""
    shape = (CROP_SIZE, CROP_SIZE)
    cell, nucleus = disk(shape, (130, 125), 70), disk(shape, (120, 120), 22)

    bodipy = np.full(shape, 220.0)
    for row, column, radius in ((90, 100, 6), (95, 150, 4), (150, 90, 8), (150, 103, 7), (170, 140, 3), (120, 170, 5), (118, 121, 3)):
        bodipy[disk(shape, (row, column), radius)] = 1500

    rows, columns = np.mgrid[:CROP_SIZE, :CROP_SIZE]
    waves = (rows + (columns // 8) % 6) % 12 < 4
    mitotracker = np.where(waves & (columns % 40 > 5), 5200, 1300) + (rows * 7 + columns * 13) % 97
    return np.stack([bodipy, mitotracker]).astype(np.uint16), cell, nucleus


def write_classifier(path: Path, threshold: float) -> None:
    """A classifier with two filters, which finds the pixels brighter than `threshold`."""
    pixels = np.random.default_rng(0).uniform(0, 8000, (2000, 1)).repeat(2, axis=1).astype(np.float32)
    labels = np.where(pixels[:, :1] > threshold, 1, 2).astype(np.uint32)
    forest = vigra.learning.RandomForest(treeCount=10)
    forest.learnRF(pixels, labels, randomSeed=1)

    with h5py.File(path, "w") as file:
        file["FeatureSelections/FeatureIds"] = [b"GaussianSmoothing"]
        file["FeatureSelections/Scales"] = [0.3, 1.0]
        file["FeatureSelections/SelectionMatrix"] = [[True, True]]
    forest.writeHDF5(str(path), "PixelClassification/ClassifierForests/Forest0000")


@pytest.fixture(scope="module")
def models_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("feature-models")
    write_classifier(directory / "lipid-droplets.ilp", threshold=3500)
    write_classifier(directory / "mitochondria.ilp", threshold=2500)
    return directory


@pytest.fixture(scope="module")
def extractor(models_directory: Path) -> FeatureExtractor:
    return FeatureExtractor(models_directory)


@pytest.mark.skipif(not REAL_MODELS.exists(), reason="needs the classifiers of the competition data")
def test_the_results_never_change() -> None:
    features = FeatureExtractor(REAL_MODELS).measure(*make_cell())
    # sums of float32 change a little between versions of NumPy (0.003 % at most on the real cells)
    np.testing.assert_allclose(features, [EXPECTED[name] for name in FEATURE_NAMES], rtol=1e-4)


def test_only_the_cell_counts(extractor: FeatureExtractor) -> None:
    image, cell_mask, nucleus_mask = make_cell()
    np.testing.assert_array_equal(
        extractor.measure(image, cell_mask, nucleus_mask),
        extractor.measure(image * cell_mask, cell_mask, nucleus_mask),
    )


def test_organelles_are_inside_the_cell(extractor: FeatureExtractor) -> None:
    image, cell_mask, nucleus_mask = make_cell()
    droplets, mitochondria = extractor.find_organelles(image, cell_mask, nucleus_mask)

    assert droplets.max() > 1 and not droplets[~cell_mask].any()
    assert mitochondria.any() and not mitochondria[~cell_mask].any()


def test_an_empty_cell_has_missing_features(extractor: FeatureExtractor) -> None:
    shape = (CROP_SIZE, CROP_SIZE)
    cell = disk(shape, (128, 128), 40)
    features = dict(zip(FEATURE_NAMES, extractor.measure(np.zeros((2, *shape), np.uint16), cell, np.zeros(shape, np.bool_))))

    assert features["Thr_LD_Count"] == 0 and np.isnan(features["Thr_LD_MeanArea_um2"])
    assert np.isnan(features["NucLipid_AreaFrac"])  # no nucleus


@pytest.mark.parametrize("start_method", ["fork", "spawn"])  # Linux, then Mac and Windows
def test_a_pool_measures_the_same(
    extractor: FeatureExtractor,
    models_directory: Path,
    start_method: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if start_method == "fork" and sys.platform == "win32":
        pytest.skip("no fork on Windows")

    monkeypatch.setattr("crunch_broad_liver_1.feature_extraction._pool._START_METHOD", start_method)
    image, cell_mask, nucleus_mask = make_cell()
    images = np.stack([image, image[:, ::-1], image])
    cell_masks, nucleus_masks = np.stack([cell_mask] * 3), np.stack([nucleus_mask] * 3)

    with FeatureExtractorPool(models_directory, processes=2) as pool:
        features = pool.measure(images, cell_masks, nucleus_masks)

    expected = [extractor.measure(*arguments) for arguments in zip(images, cell_masks, nucleus_masks)]
    np.testing.assert_array_equal(features, np.stack(expected))


def test_decimal_images_are_refused(extractor: FeatureExtractor) -> None:
    image, cell_mask, nucleus_mask = make_cell()
    decimals: Any = image / 65535
    with pytest.raises(TypeError, match="expected raw counts"):
        extractor.measure(decimals, cell_mask, nucleus_mask)


def test_a_pool_refuses_a_wrong_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="lipid-droplets.ilp"):
        FeatureExtractorPool(tmp_path)


@pytest.mark.skipif(sys.platform != "linux", reason="needs fork")
def test_the_processes_start_with_the_pool(models_directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Before a model is loaded on the GPU, not at the first batch."""
    monkeypatch.setattr("crunch_broad_liver_1.feature_extraction._pool._START_METHOD", "fork")

    with FeatureExtractorPool(models_directory, processes=2):
        assert len(multiprocessing.active_children()) == 2


def _killed(*arguments: object) -> NoReturn:
    if sys.platform == "linux":
        os.kill(os.getpid(), signal.SIGKILL)  # as the kernel does when the memory runs out
    raise AssertionError("unreachable")


@pytest.mark.skipif(sys.platform != "linux", reason="needs fork, to replace the function in the processes")
def test_a_killed_process_raises_instead_of_waiting(models_directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("crunch_broad_liver_1.feature_extraction._pool._START_METHOD", "fork")
    monkeypatch.setattr("crunch_broad_liver_1.feature_extraction._pool._measure", _killed)
    image, cell_mask, nucleus_mask = make_cell()

    with ThreadPoolExecutor(1) as waiting, FeatureExtractorPool(models_directory, processes=2) as pool:
        measuring = waiting.submit(pool.measure, image[None], cell_mask[None], nucleus_mask[None])
        with pytest.raises(BrokenProcessPool, match="ran out of memory"):
            measuring.result(timeout=60)
