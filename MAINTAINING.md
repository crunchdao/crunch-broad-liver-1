# Maintaining

## Never change the results of `feature_extraction`

The real cells (training features and scoring truth) were measured with this code and these two classifiers. A change in the results, even a better one, means measuring every real cell again.

- `tests/test_feature_extraction.py` compares one synthetic cell with stored values. Do not update them to make a test pass. This test needs the real classifiers, in `data/feature-models/` (ignored by git): **CI skips it, so run it yourself before a release**.
- The released features were measured with Python 3.11, NumPy 2.4, SciPy 1.17 and scikit-image 0.26, and this code gives exactly the same values there. With NumPy 2.2 (Python 3.10), `Cell_MitoTracker_Intensity_MassDisplacement` moves by 0.003 % at most.

## Never add the classifiers

`lipid-droplets.ilp` and `mitochondria.ilp` are ilastik projects trained by the Eric and Wendy Schmidt Center at the Broad Institute on images of the competition. They belong to the competition data, which participants only get after accepting the rules, so they must not be in this repository nor in a release. The other tests train a small classifier of their own.

## Code that exists twice

`_prediction.py` does the same work as the competition's `scoring/runner.py`, which cannot import this package: a submission may not install it. A change on one side goes to the other. The files written by both must stay byte-identical. `_interface.py` describes the classes of `runner.py`.

## No data loading

It is left out on purpose: after the model, it is the first thing participants are likely to change. The quickstarter shows how to do it. The tests use a small dataset in memory (`tests/conftest.py`).

## Why `vigra` and `fastfilters` are installed apart

They are not on PyPI, and a package cannot tell pip to look in another index. CrunchDAO's builds are at `wheels.crunchdao.com`, and their [source code](https://github.com/crunchdao/unofficial-wheels/tree/master/packages) is on GitHub. The platform knows them, so a submission only needs the `feature-extraction` extra.

conda has both for Mac and Windows, but without the metadata of pip: with the extra, pip would look for them on PyPI and fail. Hence the installation without it.

## What is public

What `crunch_broad_liver_1` exports, and the modules without a leading underscore. Those stay separate because of what they load: PyTorch and Transformers (`embedding`, `scoring`), matplotlib (`plots`), vigra and fastfilters (`feature_extraction`).

## Checks

```bash
pip install --group dev -e .[feature-extraction]
pyright  # strict, must report nothing
pytest   # the feature tests are skipped without vigra and fastfilters
```

`typings/` describes the few functions used from libraries without types. Pyright trusts these files: check them against the real library when adding a function.
