from typing import Literal, TypeAlias

TargetChannelName: TypeAlias = Literal["BODIPY", "MitoTracker"]

INPUT_CHANNEL_NAMES = (
    "Hoechst",
    "Phalloidin_WGA",
    "Brightfield",
)

TARGET_CHANNEL_NAMES: tuple[TargetChannelName, TargetChannelName] = (
    "BODIPY",
    "MitoTracker",
)

CONDITION_NAMES = (
    "normoxia baseline",
    "normoxia OA50+PA25",
    "normoxia OA100+PA50",
    "hypoxia baseline",
    "hypoxia OA50+PA25",
    "hypoxia OA100+PA50",
)

CROP_SIZE = 256
EMBEDDING_SIZE = 384
MAXIMUM_COUNT = 65535

FEATURE_NAMES_PER_CHANNEL: dict[TargetChannelName, tuple[str, ...]] = {
    "BODIPY": (
        "Unmix_BODIPY_Cyto_Mean",
        "Unmix_LD_AreaFractionCyto",
        "Thr_BODIPY_BrightAreaFrac_Cyto",
        "Thr_LD_MeanArea_um2",
        "LD_Area_um2_p90",
        "Unmix_LD_LargeAreaFraction",
        "LD_CountPer100um2Cyto",
        "Thr_LD_Count",
        "NucLipid_AreaFrac",
    ),
    "MitoTracker": (
        "Cytoplasm_MitoTracker_Intensity_MeanIntensity",
        "Mito_CV_cyto",
        "Cytoplasm_MitoTracker_Granularity_1",
        "Cytoplasm_MitoTracker_Granularity_2",
        "Cytoplasm_MitoTracker_Granularity_3",
        "Cytoplasm_MitoTracker_Granularity_4",
        "Cell_MitoTracker_Intensity_MassDisplacement",
        "v2_Mito_AreaFractionCyto",
        "v2_Mito_FragmentCountPer100um2Cyto",
        "v2_Mito_FragmentArea_um2_mean",
        "v2_Mito_LargestFragmentShare",
        "v2_Mito_SkeletonLengthPerFragment_um",
        "v2_Mito_BranchPerFragment",
        "v2_Mito_Elongation_mean",
    ),
}

FEATURE_NAMES = (
    *FEATURE_NAMES_PER_CHANNEL["BODIPY"],
    *FEATURE_NAMES_PER_CHANNEL["MitoTracker"],
)

# a missing value (NaN) counts as 0 for these features: no droplet was found. For the others, it counts as the median
ZERO_IF_MISSING = frozenset({
    "Unmix_LD_AreaFractionCyto",
    "Thr_LD_MeanArea_um2",
    "LD_Area_um2_p90",
    "Unmix_LD_LargeAreaFraction",
    "Thr_LD_Count",
    "NucLipid_AreaFrac",
})
