# -*- coding: utf-8 -*-
"""
Created on Tue Jun  2 01:00:54 2026

@author: sroto
"""

# ==========================================================
# PART 1 : IMPORTS + DATA + GIBBS + GELMAN RUBIN
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import my_linreg as mlr

plt.rcParams['font.family'] = 'Times New Roman'

# ==========================================================
# LOAD DATA
# ==========================================================

cl = 3e8

df = pd.read_csv('data.csv')

ri = df['NASA dist'].values.astype(float)
zi = df['NASA z'].values.astype(float)

vi = zi * cl
u_ri = df['sigma dist'].values.astype(float)

N = len(vi)

# ==========================================================
# WEIGHTED LEAST SQUARES FIT
# ==========================================================

slope, intercept, er_slope, er_inter, cov_val = mlr.wlsf(
    vi,
    ri,
    u_ri
)

# ==========================================================
# CHI-SQUARE CONTOURS
# ==========================================================

chisq_min = mlr.chisq(
    vi,
    ri,
    slope,
    intercept,
    u_ri
)

l1 = chisq_min + 2.30
l2 = chisq_min + 6.17

slope_range = np.linspace(
    slope - 4 * er_slope,
    slope + 4 * er_slope,
    1000
)

intercept_range = np.linspace(
    intercept - 4 * er_inter,
    intercept + 4 * er_inter,
    1000
)

m, c = np.meshgrid(
    slope_range,
    intercept_range
)

chisq_values = np.zeros(
    (len(intercept_range), len(slope_range))
)

for i in range(len(intercept_range)):
    for j in range(len(slope_range)):

        chisq_values[i, j] = mlr.chisq(
            vi,
            ri,
            slope_range[j],
            intercept_range[i],
            u_ri
        )

# ==========================================================
# POSTERIOR MEAN + COVARIANCE
# ==========================================================

mean = np.array([
    slope,
    intercept
])

cov = np.array([
    [er_slope**2, cov_val],
    [cov_val, er_inter**2]
])

print('\nCovariance Matrix:\n')
print(cov)

# ==========================================================
# MULTIPLE GIBBS CHAINS
# ==========================================================

num_samples = 10000
n_chains = 4

chains = []

for chain_id in range(n_chains):

    samples = np.zeros(
        (num_samples, 2)
    )

    # different random initialization

    samples[0, :] = np.random.multivariate_normal(
        mean,
        cov
    )

    # Gibbs sampling

    for i in range(1, num_samples):

        # ------------------------------------------
        # Sample slope conditional on intercept
        # ------------------------------------------

        x_mean = (
            mean[0]
            + cov[0, 1] / cov[1, 1]
            * (samples[i - 1, 1] - mean[1])
        )

        x_var = (
            cov[0, 0]
            - cov[0, 1]**2 / cov[1, 1]
        )

        samples[i, 0] = np.random.normal(
            x_mean,
            np.sqrt(x_var)
        )

        # ------------------------------------------
        # Sample intercept conditional on slope
        # ------------------------------------------

        y_mean = (
            mean[1]
            + cov[1, 0] / cov[0, 0]
            * (samples[i, 0] - mean[0])
        )

        y_var = (
            cov[1, 1]
            - cov[1, 0]**2 / cov[0, 0]
        )

        samples[i, 1] = np.random.normal(
            y_mean,
            np.sqrt(y_var)
        )

    chains.append(samples)

# ==========================================================
# GELMAN RUBIN FUNCTION
# ==========================================================

def gelman_rubin(
        chains,
        parameter_index):

    n = min(
        len(chain)
        for chain in chains
    )

    samples = np.array([

        chain[:n, parameter_index]

        for chain in chains
    ])

    chain_means = np.mean(
        samples,
        axis=1
    )

    # between-chain variance

    B = (
        n
        * np.var(
            chain_means,
            ddof=1
        )
    )

    # within-chain variance

    W = np.mean(
        np.var(
            samples,
            axis=1,
            ddof=1
        )
    )

    # posterior variance estimate

    Vhat = (
        ((n - 1) / n) * W
        + B / n
    )

    Rhat = np.sqrt(
        Vhat / W
    )

    return Rhat

# ==========================================================
# COMPUTE GELMAN RUBIN
# ==========================================================

Rhat_slope = gelman_rubin(
    chains,
    0
)

Rhat_intercept = gelman_rubin(
    chains,
    1
)

print(
    f'\nGelman-Rubin statistic (Slope) = '
    f'{Rhat_slope}'
)

print(
    f'Gelman-Rubin statistic (Intercept) = '
    f'{Rhat_intercept}'
)

# ==========================================================
# COMBINE CHAINS
# ==========================================================

all_samples = np.vstack(
    chains
)

slopem = np.mean(
    all_samples[:, 0]
)

slopesd = np.std(
    all_samples[:, 0]
)

interm = np.mean(
    all_samples[:, 1]
)

intersd = np.std(
    all_samples[:, 1]
)

print(
    '\nSlope:',
    slopem,
    '+/-',
    slopesd
)

print(
    'Intercept:',
    interm,
    '+/-',
    intersd
)

# ==========================================================
# PART 2 : POLISHED POSTERIOR PLOTS
# ==========================================================

fig = plt.figure(
    figsize=(15, 12)
)

title_size = 22
label_size = 20
tick_size = 17
legend_size = 20

# ==========================================================
# TOP LEFT : INTERCEPT MARGINAL POSTERIOR
# ==========================================================

ax1 = plt.subplot2grid(
    (2, 2),
    (0, 0)
)

ax1.hist(
    all_samples[:, 1],
    bins=50,
    density=True,
    alpha=0.4,
    color='royalblue',
    edgecolor='navy',
    linewidth=1
)

ax1.axvline(
    x=interm,
    color='red',
    linestyle='-',
    linewidth=2.5,
    label='MAP Estimate'
)

ax1.axvline(
    x=intercept,
    color='black',
    linestyle='--',
    linewidth=2.5,
    label='MLE Estimate'
)

ax1.set_title(
    "Intercept Marginal Posterior",
    fontsize=title_size
)

ax1.set_xlabel(
    "Intercept",
    fontsize=label_size
)

ax1.set_ylabel(
    "Density",
    fontsize=label_size
)

ax1.tick_params(
    axis='both',
    labelsize=tick_size
)

ax1.legend(
    fontsize=legend_size
)

# ==========================================================
# BOTTOM LEFT : JOINT POSTERIOR
# ==========================================================

ax3 = plt.subplot2grid(
    (2, 2),
    (1, 0)
)

ax3.plot(
    all_samples[:, 0],
    all_samples[:, 1],
    'o',
    markersize=3,
    alpha=0.25,
    color='lightsteelblue'
)

ax3.contour(
    m,
    c,
    chisq_values,
    levels=[l1, l2],
    colors=['black', 'black'],
    linewidths=2
)

ax3.plot(
    slope,
    intercept,
    '*',
    markersize=10,
    color='black',
    label='MLE Estimate'
)

ax3.plot(
    slopem,
    interm,
    '*',
    markersize=10,
    color='red',
    label='MAP Estimate'
)

ax3.set_title(
    "Joint Posterior",
    fontsize=title_size
)

ax3.set_xlabel(
    "Slope",
    fontsize=label_size
)

ax3.set_ylabel(
    "Intercept",
    fontsize=label_size
)

ax3.tick_params(
    axis='both',
    labelsize=tick_size
)

ax3.legend(
    fontsize=legend_size
)

# ==========================================================
# BOTTOM RIGHT : SLOPE MARGINAL POSTERIOR
# ==========================================================

ax4 = plt.subplot2grid(
    (2, 2),
    (1, 1)
)

ax4.hist(
    all_samples[:, 0],
    bins=50,
    density=True,
    alpha=0.4,
    color='forestgreen',
    edgecolor='darkgreen',
    linewidth=1
)

ax4.axvline(
    x=slopem,
    color='red',
    linestyle='-',
    linewidth=2.5,
    label='MAP Estimate'
)

ax4.axvline(
    x=slope,
    color='black',
    linestyle='--',
    linewidth=2.5,
    label='MLE Estimate'
)

ax4.set_title(
    "Slope Marginal Posterior",
    fontsize=title_size
)

ax4.set_xlabel(
    "Slope",
    fontsize=label_size
)

ax4.set_ylabel(
    "Density",
    fontsize=label_size
)

ax4.tick_params(
    axis='both',
    labelsize=tick_size
)

ax4.legend(
    fontsize=legend_size
)

# ==========================================================
# SAVE + SHOW
# ==========================================================

plt.tight_layout(
    pad=2.5
)

plt.savefig(
    "gibbs_posterior.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()