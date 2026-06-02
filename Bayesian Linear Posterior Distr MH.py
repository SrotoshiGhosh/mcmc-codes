# -*- coding: utf-8 -*-
"""
Created on Tue Jun  2 01:22:23 2026

@author: sroto
"""

# ==========================================================
# PART 1 : IMPORTS + DATA + MULTI-CHAIN MH + G-R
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
# CLASSICAL WEIGHTED LEAST SQUARES FIT
# ==========================================================

slope, intercept, er_slope, er_inter, cov_val = mlr.wlsf(
    vi,
    ri,
    u_ri
)

print('\nClassical Estimates\n')
print('Slope:', slope)
print('Intercept:', intercept)

# ==========================================================
# LIKELIHOOD
# ==========================================================

def likelihood(
        vi,
        ri,
        slope,
        intercept,
        sigma):

    model = slope * vi + intercept

    return -0.5 * np.sum(
        ((ri - model) / sigma)**2
    )

# ==========================================================
# PRIOR
# ==========================================================

def prior(
        slope,
        intercept,
        mu_slope,
        tau_slope,
        mu_intercept,
        tau_intercept):

    prior_slope = -0.5 * (
        (slope - mu_slope)
        / tau_slope
    )**2

    prior_intercept = -0.5 * (
        (intercept - mu_intercept)
        / tau_intercept
    )**2

    return (
        prior_slope
        + prior_intercept
    )

# ==========================================================
# POSTERIOR
# ==========================================================

def posterior(
        vi,
        ri,
        slope,
        intercept,
        sigma,
        mu_slope,
        tau_slope,
        mu_intercept,
        tau_intercept):

    return (

        likelihood(
            vi,
            ri,
            slope,
            intercept,
            sigma
        )

        +

        prior(
            slope,
            intercept,
            mu_slope,
            tau_slope,
            mu_intercept,
            tau_intercept
        )
    )

# ==========================================================
# CONTOUR LEVELS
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
    (len(intercept_range),
     len(slope_range))
)

for i in range(
        len(intercept_range)):

    for j in range(
            len(slope_range)):

        chisq_values[i, j] = mlr.chisq(
            vi,
            ri,
            slope_range[j],
            intercept_range[i],
            u_ri
        )

# ==========================================================
# PRIOR SETTINGS
# ==========================================================

mu_slope = slope
tau_slope = er_slope

mu_intercept = intercept
tau_intercept = er_inter

print('\nPrior Information\n')

print(
    'Slope prior:',
    mu_slope,
    '+/-',
    tau_slope
)

print(
    'Intercept prior:',
    mu_intercept,
    '+/-',
    tau_intercept
)

# ==========================================================
# MULTIPLE MH CHAINS
# ==========================================================

num_samples = 1000000
burn_in = 1000
n_chains = 4

proposal_width_slope = 0.000001
proposal_width_intercept = 1

chains = []
acceptance_rates = []

initial_points = [

    [slope - 2*er_slope,
     intercept - 2*er_inter],

    [slope - er_slope,
     intercept - er_inter],

    [slope + er_slope,
     intercept + er_inter],

    [slope + 2*er_slope,
     intercept + 2*er_inter]
]

for chain_id in range(
        n_chains):

    samples = np.zeros(
        (num_samples, 2)
    )

    samples[0, :] = (
        initial_points[chain_id]
    )

    accepted = 0

    for i in range(
            1,
            num_samples):

        current_slope = (
            samples[i-1,0]
        )

        current_intercept = (
            samples[i-1,1]
        )

        # proposal

        proposed_slope = (
            np.random.normal(
                current_slope,
                proposal_width_slope
            )
        )

        proposed_intercept = (
            np.random.normal(
                current_intercept,
                proposal_width_intercept
            )
        )

        posterior_current = (
            posterior(
                vi,
                ri,
                current_slope,
                current_intercept,
                u_ri,
                mu_slope,
                tau_slope,
                mu_intercept,
                tau_intercept
            )
        )

        posterior_proposed = (
            posterior(
                vi,
                ri,
                proposed_slope,
                proposed_intercept,
                u_ri,
                mu_slope,
                tau_slope,
                mu_intercept,
                tau_intercept
            )
        )

        acceptance_prob = min(
            1,
            np.exp(
                posterior_proposed
                -
                posterior_current
            )
        )

        # accept / reject

        if np.random.rand() < acceptance_prob:

            samples[i,:] = [

                proposed_slope,
                proposed_intercept
            ]

            accepted += 1

        else:

            samples[i,:] = [

                current_slope,
                current_intercept
            ]

    samples = samples[
        burn_in:
    ]

    chains.append(samples)

    acceptance_rates.append(

        accepted
        /
        (num_samples - 1)
    )

# ==========================================================
# GELMAN RUBIN
# ==========================================================

def gelman_rubin(
        chains,
        parameter_index):

    n = min(
        len(chain)
        for chain in chains
    )

    samples = np.array([

        chain[:n,
              parameter_index]

        for chain in chains
    ])

    chain_means = np.mean(
        samples,
        axis=1
    )

    B = (

        n

        *

        np.var(
            chain_means,
            ddof=1
        )
    )

    W = np.mean(

        np.var(
            samples,
            axis=1,
            ddof=1
        )
    )

    Vhat = (

        ((n - 1) / n)

        * W

        + B / n
    )

    return np.sqrt(
        Vhat / W
    )

# ==========================================================
# COMPUTE G-R
# ==========================================================

Rhat_slope = gelman_rubin(
    chains,
    0
)

Rhat_intercept = gelman_rubin(
    chains,
    1
)

mean_acceptance = np.mean(
    acceptance_rates
)

print('\nConvergence\n')

print(
    f'R̂(Slope) = '
    f'{Rhat_slope}'
)

print(
    f'R̂(Intercept) = '
    f'{Rhat_intercept}'
)

print(
    f'Mean Acceptance Rate = '
    f'{mean_acceptance:.4f}'
)

# ==========================================================
# COMBINE CHAINS
# ==========================================================

all_samples = np.vstack(
    chains
)

slope_mean = np.mean(
    all_samples[:,0]
)

slope_sd = np.std(
    all_samples[:,0]
)

intercept_mean = np.mean(
    all_samples[:,1]
)

inter_sd = np.std(
    all_samples[:,1]
)

print('\nPosterior Estimates\n')

print(
    'Slope:',
    slope_mean,
    '+/-',
    slope_sd
)

print(
    'Intercept:',
    intercept_mean,
    '+/-',
    inter_sd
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
    x=intercept_mean,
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
    markersize=2,
    alpha=0.08,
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
    slope_mean,
    intercept_mean,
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
    x=slope_mean,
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
    "mh_posterior.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

# ==========================================================
# TRACE PLOTS (MH LINEAR REGRESSION)
# ==========================================================

def trace_plots(chains):

    title_size = 22
    label_size = 20
    tick_size = 17
    legend_size = 18

    colors = [
        'royalblue',
        'crimson',
        'forestgreen',
        'darkorange'
    ]

    # chain initializations
    initial_points = [

        [slope - 2*er_slope,
         intercept - 2*er_inter],

        [slope - er_slope,
         intercept - er_inter],

        [slope + er_slope,
         intercept + er_inter],

        [slope + 2*er_slope,
         intercept + 2*er_inter]
    ]

    # ======================================================
    # SLOPE TRACE PLOT
    # ======================================================

    plt.figure(figsize=(10, 6))

    for i, chain in enumerate(chains):

        start_slope, start_intercept = initial_points[i]

        plt.plot(
            chain[:, 0],
            color=colors[i],
            linewidth=0.8,
            alpha=0.9
        )

        # starting point marker
        plt.scatter(
            0,
            chain[0,0],
            s=250,
            color=colors[i],
            marker='*',
            edgecolor='black',
            linewidth=1.3,
            zorder=10,
            label=rf'Chain {i+1}:start'
        )

    plt.title(
        'Trace Plot for Slope',
        fontsize=title_size
    )

    plt.xlabel(
        'Iteration',
        fontsize=label_size
    )

    plt.ylabel(
        'Slope',
        fontsize=label_size
    )

    plt.xticks(fontsize=tick_size)
    plt.yticks(fontsize=tick_size)

    plt.legend(
        fontsize=legend_size,
        loc='upper left'
    )

    plt.tight_layout(
        pad=2.5
    )

    plt.savefig(
        'trace_slope.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()

    # ======================================================
    # INTERCEPT TRACE PLOT
    # ======================================================

    plt.figure(figsize=(10, 6))

    for i, chain in enumerate(chains):

        start_slope, start_intercept = initial_points[i]

        plt.plot(
            chain[:, 1],
            color=colors[i],
            linewidth=0.8,
            alpha=0.9
        )

        plt.scatter(
            0,
            chain[0,1],
            s=250,
            color=colors[i],
            marker='*',
            edgecolor='black',
            linewidth=1.3,
            zorder=10,
            label=rf'Chain {i+1}: start'
        )

    plt.title(
        'Trace Plot for Intercept',
        fontsize=title_size
    )

    plt.xlabel(
        'Iteration',
        fontsize=label_size
    )

    plt.ylabel(
        'Intercept',
        fontsize=label_size
    )

    plt.xticks(fontsize=tick_size)
    plt.yticks(fontsize=tick_size)

    plt.legend(
        fontsize=legend_size, loc='upper left'
    )

    plt.tight_layout(
        pad=2.5
    )

    plt.savefig(
        'trace_intercept.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()
    
trace_plots(chains)