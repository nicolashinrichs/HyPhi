"""Aggregated FRC permutation testing on CCORR matrices via energy distance and dcor statistics."""

# %% Import

import json
import os
import sys
from pathlib import Path

import numpy as np
from hyphi.configs import config, resolve_loc_paths
from hyphi.io import load_config
from joblib import Parallel, delayed
from scipy.stats import energy_distance
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm
from tqdm_joblib import tqdm_joblib  # TODO: needs to be added to optional dependencies of experiment in pyproject.toml

# %% Set global vars & paths >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o

# Load hyphi config
config.init()

# Load the configuration parameters into a dictionary
config = resolve_loc_paths(load_config(Path(config.paths.experiments.configs, sys.argv[1])))

# If the pooled results directory doesn't exist, make it
Path(config["pooled_result_loc"]).absolute().mkdir(parents=True, exist_ok=True)

# Type of curvature
curv_type = sys.argv[2]
assert curv_type in ["FRC", "AFRC"], f"Curvature type ({curv_type}) must be one of (FRC, AFRC)!"


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def data_path_constructor(dyad, trial_type, curvature, config):
    """Construct the data path by curvature type."""
    if curvature == "FRC":
        return os.path.abspath(
            os.path.join(
                config["result_loc"],
                f"CCORR_FRC_matrix_dyad_{dyad}_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
    if curvature == "AFRC":
        return os.path.abspath(
            os.path.join(
                config["result_loc"],
                f"CCORR_aug_FRC_matrix_dyad_{dyad}_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
    return None


def result_path_constructor(dyad, trial_type, curvature, config, pooling):
    """Construct the data path by curvature type."""
    assert pooling in ["trial", "window"]
    if curvature == "FRC":
        FRCpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_FRC_{pooling}_pooling_matrix_dyad_{dyad}_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
        Hpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_FRC_{pooling}_pooling_entropy_dyad_{dyad}_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
        Qpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_FRC_{pooling}_pooling_quantiles_dyad_{dyad}_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
    elif curvature == "AFRC":
        FRCpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_aug_FRC_{pooling}_pooling_matrix_dyad_{dyad}_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
        Hpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_aug_FRC_{pooling}_pooling_entropy_dyad_{dyad}_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
        Qpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_aug_FRC_{pooling}_pooling_quantiles_dyad_{dyad}_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
    return FRCpath, Hpath, Qpath


def dyad_pooled_path_constructor(trial_type, curvature, config, pooling):
    assert pooling in ["trial", "window"]
    if curvature == "FRC":
        FRCpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_FRC_{pooling}_pooling_matrix_dyad_pooled_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
        Hpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_FRC_{pooling}_pooling_entropy_dyad_pooled_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
        Qpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_FRC_{pooling}_pooling_quantiles_dyad_pooled_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
    elif curvature == "AFRC":
        FRCpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_aug_FRC_{pooling}_pooling_matrix_dyad_pooled_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
        Hpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_aug_FRC_{pooling}_pooling_entropy_dyad_pooled_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
        Qpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_aug_FRC_{pooling}_pooling_quantiles_dyad_pooled_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
    return FRCpath, Hpath, Qpath


def fully_pooled_path_constructor(trial_type, curvature, config):
    if curvature == "FRC":
        FRCpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_FRC_matrix_fully_pooled_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
    elif curvature == "AFRC":
        FRCpath = os.path.abspath(
            os.path.join(
                config["pooled_result_loc"],
                f"CCORR_aug_FRC_matrix_fully_pooled_trial_type_{trial_type}_config_{config['config_id']}.npy",
            )
        )
    return FRCpath


# Load data
data = {
    d: {tt: np.load(data_path_constructor(d, tt, curv_type, config)) for tt in config["trial_types"]}
    for d in config["dyads"]
}

# Pool all dyads, trials and windows per trial type: (8, 10 * 30 * 4 * 128 * 128)
fully_pooled_across_everything = {}

for tt in config["trial_types"]:
    # Start from original data across all dyads
    all_dyad_data = [data[d][tt] for d in config["dyads"]]  # list of (8,30,4,128,128)

    # Stack dyads: (10, 8, 30, 4, 128, 128)
    stacked = np.stack(all_dyad_data, axis=0)

    # Reorder to (8, 10, 30, 4, 128, 128)
    reordered = np.transpose(stacked, (1, 0, 2, 3, 4, 5))

    # Flatten all dimensions after freq: (8, 10*30*4*128*128)
    fully_pooled = reordered.reshape(8, -1)

    fully_pooled_across_everything[tt] = fully_pooled

    # Save data
    FRCpath = fully_pooled_path_constructor(tt, curv_type, config)
    np.save(FRCpath, fully_pooled)

# ================== #
# Hypothesis Testing #
# ================== #

# fully_pooled_across_everything[tt][freq] holds 10*30*4*128*128 values


def single_permutation_perm(all_c, split_sizes, test_statistic):
    """Compute the statistic of one permutation."""
    np.random.shuffle(all_c)
    perm_curvs = np.split(all_c, np.cumsum(split_sizes)[:-1])
    return test_statistic(perm_curvs)


def fast_energy_test_parallel(curvs, n_perm=1000, sample_size=50000, n_jobs=-1):
    """Run the energy distance test in parallel threads."""
    # Downsample first
    sampled_curvs = [c[np.random.choice(len(c), min(sample_size, len(c)), replace=False)] for c in curvs]

    def test_statistic(data_list):
        dists = [
            energy_distance(data_list[i], data_list[j])
            for i in range(len(data_list))
            for j in range(i + 1, len(data_list))
        ]
        return np.mean(dists)

    obs_stat = test_statistic(sampled_curvs)

    # Parallel permutations
    all_c = np.concatenate(sampled_curvs)
    split_sizes = [len(c) for c in sampled_curvs]

    perm_stats = Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(single_permutation_perm)(all_c.copy(), split_sizes, test_statistic) for _ in range(n_perm)
    )

    p_value = np.mean(np.array(perm_stats) >= obs_stat)
    return {"observed_statistic": obs_stat, "p_value": p_value}


def test_trial_types_per_freq(fully_pooled, trial_types, freq_bands, n_perm=1000, sample_size=50000, n_jobs=-1):
    results = []
    for f in tqdm(range(len(freq_bands)), desc="Frequency Bands, Omnibus"):
        curvs = [fully_pooled[tt][f, :] for tt in trial_types]
        r = fast_energy_test_parallel(curvs, n_perm, sample_size, n_jobs)
        results.append(
            {
                "frequency_band": freq_bands[f],
                "observed_statistic": r["observed_statistic"],
                "p_value": r["p_value"],
                "significant": r["p_value"] < 0.05,
            }
        )
    return results


def pairwise_energy_tests(fully_pooled, trial_types, freq_bands, n_perm=1000, sample_size=50000, n_jobs=-1):
    """Run the 24 pairwise tests (8 frequency bands, 3 pairs) in parallel threads."""

    def single_pair_test(f, i, j):
        # Downsample for speed
        curvs = [
            fully_pooled[tt][f, np.random.choice(len(fully_pooled[tt][f]), sample_size, replace=False)]
            for tt in trial_types
        ]

        obs_d = energy_distance(curvs[i], curvs[j])

        # Parallel permutations for this pair
        all_c_pair = np.concatenate([curvs[i], curvs[j]])
        na = len(curvs[i])

        perm_ds = Parallel(n_jobs=n_jobs, backend="threading")(
            delayed(lambda x: energy_distance(x[:na], x[na:]))(np.random.permutation(all_c_pair))
            for _ in range(n_perm)
        )

        p_val = np.mean(np.array(perm_ds) >= obs_d)
        return {
            "frequency_band": freq_bands[f],
            "pair": f"{trial_types[i]}-{trial_types[j]}",
            "observed_statistic": float(obs_d),
            "p_value": float(p_val),
            "significant": p_val < 0.05,
        }

    # 8 frequency bands x 3 pairs
    pairs = [(0, 1), (0, 2), (1, 2)]
    all_tests = [(f, i, j) for f in range(len(freq_bands)) for i, j in pairs]

    with tqdm_joblib(desc="Pairwise Tests (24 total)", total=len(all_tests)):
        results = Parallel(n_jobs=n_jobs, backend="threading")(delayed(single_pair_test)(*test) for test in all_tests)

    return results


def save_hypothesis_test_results_json(
    results_omnibus,
    rejected_omnibus,
    p_corrected_omnibus,
    results_pair,
    rejected_pair,
    p_corrected_pair,
    config,
    json_path,
):
    """
    Save omnibus and pairwise test results (with Holm-corrected p-values) to JSON.

    Parameters
    ----------
    results_omnibus : list of dict
        Output of test_trial_types_per_freq, e.g.
        [
          {
            'frequency_band': 'theta',
            'observed_statistic': ...,
            'p_value': ...,
            'significant': ...
          },
          ...
        ]
    rejected_omnibus : array-like of bool
        Holm-rejected flags for each omnibus test (len = n_freq_bands).
    p_corrected_omnibus : array-like of float
        Holm-corrected p-values for omnibus tests.

    results_pair : list of dict
        Output of pairwise_energy_tests, e.g.
        [
          {
            'frequency_band': 'theta',
            'pair': 'type1-type2',
            'observed_statistic': ...,
            'p_value': ...,
            'significant': ...
          },
          ...
        ]
    rejected_pair : array-like of bool
        Holm-rejected flags for each pairwise test (len = n_freq_bands * 3).
    p_corrected_pair : array-like of float
        Holm-corrected p-values for pairwise tests.

    config : dict
        Config with at least "trial_types" and "freq_bands".
    json_path : str
        Path to output JSON file.

    """
    # Build omnibus results keyed by frequency band
    omnibus_out = {}
    for i, r in enumerate(results_omnibus):
        band = r["frequency_band"]
        omnibus_out[band] = {
            "observed_statistic": float(r["observed_statistic"]),
            "p_raw": float(r["p_value"]),
            "p_holm": float(p_corrected_omnibus[i]),
            "significant_raw": bool(r.get("significant", False)),
            "significant_holm": bool(rejected_omnibus[i]),
        }

    # Build pairwise results keyed by frequency band → pair
    pairwise_out = {}
    for i, r in enumerate(results_pair):
        band = r["frequency_band"]
        pair = r["pair"]
        if band not in pairwise_out:
            pairwise_out[band] = {}
        pairwise_out[band][pair] = {
            "observed_statistic": float(r["observed_statistic"]),
            "p_raw": float(r["p_value"]),
            "p_holm": float(p_corrected_pair[i]),
            "significant_raw": bool(r.get("significant", False)),
            "significant_holm": bool(rejected_pair[i]),
        }

    output = {
        "description": "Energy-distance omnibus and pairwise tests with Holm correction",
        "alpha": 0.05,
        "trial_types": config["trial_types"],
        "freq_bands": config["freq_bands"],
        "omnibus": omnibus_out,
        "pairwise": pairwise_out,
    }

    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)

    return output


# %% __main__  >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o

# Run omnibus analysis
results = test_trial_types_per_freq(
    fully_pooled_across_everything,
    config["trial_types"],
    config["freq_bands"],
    n_perm=config["nhst_perm"],
    sample_size=config["nhst_subsample"],
)
print("Uncorrected omnibus results:")
for r in results:
    print(
        f"Freq {r['frequency_band']}: stat={r['observed_statistic']:.4f}, p={r['p_value']:.4f}, sig={r['significant']}"
    )

# Correct the 8 p-values for multiple testing
p_values = [r["p_value"] for r in results]

# Holm-Bonferroni (step-down)
rejected, p_corrected, _, _ = multipletests(p_values, alpha=0.05, method="holm")

print("Omnibus results after correcting for multiple comparisons:")
for f, (reject, p_corr) in enumerate(zip(rejected, p_corrected)):
    print(f"Freq {results[f]['frequency_band']}: p={p_values[f]:.4f} → p_corr={p_corr:.4f}, sig={reject}")

# Run pairwise tests
results_pair = pairwise_energy_tests(
    fully_pooled_across_everything,
    config["trial_types"],
    config["freq_bands"],
    n_perm=config["nhst_perm"],
    sample_size=config["nhst_subsample"],
)
print("Uncorrected pairwise results:")
for r in results_pair:
    print(
        f"Freq {r['frequency_band']}, Pair {r['pair']}: stat={r['observed_statistic']:.4f}, p={r['p_value']:.4f}, sig={r['significant']}"
    )

# Correct the 24 p-values for multiple testing
p_values_pair = [r["p_value"] for r in results_pair]

# Holm-Bonferroni (step-down)
rejected_pair, p_corrected_pair, _, _ = multipletests(p_values_pair, alpha=0.05, method="holm")

print("Pairwise results after correcting for multiple comparisons:")
for f, (reject, p_corr) in enumerate(zip(rejected_pair, p_corrected_pair)):
    print(
        f"Freq {results_pair[f]['frequency_band']}, Pair {results_pair[f]['pair']}: p={p_values_pair[f]:.4f} → p_corr={p_corr:.4f}, sig={reject}"
    )

# Summary
significant_pairs = sum(rejected_pair)
print(f"\n{significant_pairs}/24 pairwise tests significant (Holm-corrected)")


# Save the results
fullpoolstats = os.path.abspath(
    os.path.join(
        config.paths.experiments.configs,
        f"fully_pooled_{curv_type}_energy_stat_trial_types_n_perm_{config['nhst_perm']}_ sample_size_{config['nhst_subsample']}.json",
    )
)

_ = save_hypothesis_test_results_json(
    results_omnibus=results,
    rejected_omnibus=rejected,
    p_corrected_omnibus=p_corrected,
    results_pair=results_pair,
    rejected_pair=rejected_pair,
    p_corrected_pair=p_corrected_pair,
    config=config,
    json_path=fullpoolstats,
)

# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
