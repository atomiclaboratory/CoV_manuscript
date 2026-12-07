import os
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
DATA_OUT_DIR = OUTPUT_DIR / "data"
PLOTS_DIR = OUTPUT_DIR / "plots"

RAW_DATA_FILE = DATA_DIR / "pitch_serology_data.csv"
INVENTORY_FILE = DATA_OUT_DIR / "data_inventory.txt"
SUMMARY_FILE = OUTPUT_DIR / "statistical_summary.txt"

RANDOM_STATE = 42
CV_FOLDS = 5
CV_REPEATS = 10
N_PERMUTATIONS = 1000
N_BOOTSTRAP = 1000
N_JOBS = min(os.cpu_count() or 1, 16)
L1_C_GRID = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0)

N_SEROCONV_THRESHOLD = 3874.0
N_SEROCONV_FOLD = 2.0

VISIT_ORDER = (
    "baseline",
    "v1plus7",
    "v1plus14",
    "v1plus28",
    "prev2",
    "v2plus7",
    "v2plus14",
    "v2plus28",
    "v2plus90",
    "v2plus180",
    "prev3",
    "v3plus28",
    "v3plus90",
    "v3plus180",
)

ANTIBODY_COLUMNS = (
    "229e_s",
    "cov_1s",
    "cov2_rbd",
    "cov_2n",
    "cov_2s",
    "hku1_s",
    "mers_s",
    "nl63_s",
    "oc43_s",
)

ENDEMIC_HCOVS = ("229e_s", "hku1_s", "nl63_s", "oc43_s")
BETA_HCOVS = ("oc43_s", "hku1_s")
ALPHA_HCOVS = ("229e_s", "nl63_s")
BACKGROUND_HCOVS = ("mers_s", "cov_1s")

FUNCTIONAL_COLUMNS = (
    "ace2_spike_b",
    "ace2_spike_alpha",
    "ace2_spike_beta",
    "ace2_spike_gamma",
    "ace2_spike_delta",
    "ace2_rbd_b",
    "ace2_rbd_alpha",
    "ace2_rbd_beta",
    "ace2_rbd_gamma",
    "mna_b",
    "mna_delta",
    "mna_beta",
    "mna_gamma",
    "mna_omicron_ba1",
    "mna_omicron_ba2",
    "mna_omicron_ba5",
)


def make_output_dirs() -> None:
    for directory in (OUTPUT_DIR, CHECKPOINT_DIR, DATA_OUT_DIR, PLOTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def setup_plotting_theme() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "figure.figsize": (6.5, 5.0),
            "font.size": 10,
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.title_fontsize": 10,
            "lines.linewidth": 1.8,
            "lines.markersize": 5,
        }
    )
    sns.set_theme(style="ticks", context="paper")


PALETTE = sns.color_palette("colorblind")
