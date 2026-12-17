"""The organizers' code that measures the 23 handcrafted features. The real cells were measured with exactly this code."""

try:
    import fastfilters as _fastfilters  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import vigra as _vigra  # noqa: F401  # pyright: ignore[reportUnusedImport]
except ImportError as error:
    raise ImportError(
        "measuring the features needs vigra and fastfilters, which are not on PyPI.\n"
        "Linux:\n"
        "  pip install --no-deps --index-url https://wheels.crunchdao.com/simple vigra==1.12.3 fastfilters==0.3.post5\n"
        "  pip install crunch-broad-liver-1[feature-extraction]\n"
        "Mac and Windows:\n"
        "  conda install -c conda-forge -c ilastik-forge vigra=1.12.3 fastfilters=0.3.post5 h5py scikit-image scipy"
    ) from error

from crunch_broad_liver_1.feature_extraction._extractor import FeatureExtractor
from crunch_broad_liver_1.feature_extraction._pool import FeatureExtractorPool

__all__ = ["FeatureExtractor", "FeatureExtractorPool"]
