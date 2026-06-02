# -*- coding: utf-8 -*-
"""
Created on Mon Jun  1 23:33:08 2026

@author: sroto
"""

# ==========================================================
# PART 1 : IMPORTS + MODEL + MCMC
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats

plt.rcParams['font.family'] = 'Times New Roman'

df = pd.read_csv('ratradata.csv')

xi = df['z'].values.astype(float)
yi = df['H(z)'].values.astype(float)
sigi = df['sigma H'].values.astype(float)

def model(H0, Omega_m, z):
    return H0 * np.sqrt(Omega_m * (1 + z)**3 + (1 - Omega_m))

def chisq(H0, Omega_m):
    return np.sum(((yi - model(H0, Omega_m, xi)) / sigi)**2)

def likelihood(H0, Omega_m):
    return -0.5 * chisq(H0, Omega_m)

# PRIORS
def prior(H0, Omega_m, prior_choice):

    # PRIOR 1
    if prior_choice == 1:

        Hmean, Hsd = 68, 2.8
        Wmean, Wplus, Wminus = 0.25, 0.039, 0.043

        prior_H = -0.5 * ((H0 - Hmean) / Hsd)**2

        if Omega_m < Wmean:
            prior_W = -0.5 * ((Omega_m - Wmean) / Wminus)**2
        else:
            prior_W = -0.5 * ((Omega_m - Wmean) / Wplus)**2

        return prior_H + prior_W

    # PRIOR 2
    elif prior_choice == 2:

        Hmean, Hsd = 73.8, 2.4
        Wmean, Wplus, Wminus = 0.25, 0.039, 0.043

        prior_H = -0.5 * ((H0 - Hmean) / Hsd)**2

        if Omega_m < Wmean:
            prior_W = -0.5 * ((Omega_m - Wmean) / Wminus)**2
        else:
            prior_W = -0.5 * ((Omega_m - Wmean) / Wplus)**2

        return prior_H + prior_W

    # PRIOR 3
    elif prior_choice == 3:

        Hmean, Hsd = 68, 2.8
        prior_H = -0.5 * ((H0 - Hmean) / Hsd)**2
        prior_W = 0.28

        return prior_H + prior_W

    # PRIOR 4
    elif prior_choice == 4:

        Hmean, Hsd = 73.8, 2.4
        prior_H = -0.5 * ((H0 - Hmean) / Hsd)**2
        prior_W = 0.42

        return prior_H + prior_W

    # PRIOR 5
    elif prior_choice == 5:

        Hmean, Hsd = 73.4, 1.1
        Wmean, Wsd = 0.306, 0.057

        prior_H = -0.5 * ((H0 - Hmean) / Hsd)**2
        prior_W = -0.5 * ((Omega_m - Wmean) / Wsd)**2

        return prior_H + prior_W

def posterior(H0, Omega_m, prior_choice):
    return likelihood(H0, Omega_m) + prior(H0, Omega_m, prior_choice)

def run_multiple_chains(prior_choice,
                        num_samples=1000000,
                        burn_in=1000,
                        thin=10,
                        n_chains=4):

    proposal_width_H = 1.0
    proposal_width_W = 0.04

    initial_points = [
        [60, 0.15],
        [68, 0.25],
        [75, 0.35],
        [82, 0.45]
    ]

    chains = []
    acceptance_rates = []

    for chain_id in range(n_chains):

        samples = np.zeros((num_samples, 2))
        samples[0] = initial_points[chain_id]

        accepted = 0

        for i in range(1, num_samples):

            currentH, currentW = samples[i - 1]
            proposedH = np.random.normal(currentH,proposal_width_H)
            proposedW = np.random.normal(currentW,proposal_width_W)
            post_current = posterior(currentH,currentW,prior_choice)
            post_proposed = posterior(proposedH,proposedW,prior_choice)
            acceptance_prob = min(1,np.exp(post_proposed - post_current))

            if np.random.rand() < acceptance_prob:
                samples[i] = [proposedH,proposedW]
                accepted += 1

            else:
                samples[i] = [currentH,currentW]

        samples = samples[burn_in::thin]
        chains.append(samples)
        acceptance_rates.append(accepted / (num_samples - 1))

    return chains, acceptance_rates

# ==========================================================
# GELMAN RUBIN
# ==========================================================

def gelman_rubin(chains, parameter_index):

    n = min(len(c) for c in chains)

    samples = np.array([c[:n, parameter_index] for c in chains])
    chain_means = np.mean(samples, axis=1)
    B = n * np.var(chain_means,ddof=1)
    W = np.mean(np.var(samples,axis=1,ddof=1))

    Vhat = ((n - 1) / n) * W + B / n

    return np.sqrt(Vhat / W)

# ==========================================================
# TRACE PLOTS (FIXED VERSION)
# ==========================================================

def trace_plots(
        chains,
        prior_choice):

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

    initial_points = [

        [60, 0.15],
        [68, 0.25],
        [75, 0.35],
        [82, 0.45]

    ]

    # ======================================================
    # H0 TRACE PLOT
    # ======================================================

    plt.figure(figsize=(10, 6))

    for i, chain in enumerate(chains):

        startH, startW = initial_points[i]

        plt.plot(
            chain[:, 0],
            color=colors[i],
            linewidth=0.8,
            alpha=0.9,
            label=rf'Chain {i+1}: $H_0={startH}$'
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
            zorder=10
        )

        # stagger annotation positions
        plt.annotate(
            f'Start {i+1}',
            xy=(0, chain[0,0]),
            xytext=(25, 15 - 18*i),
            textcoords='offset points',
            fontsize=14
        )

    plt.title(
        rf'Trace Plot for $H_0$ (Prior {prior_choice})',
        fontsize=title_size
    )

    plt.xlabel(
        'Iteration',
        fontsize=label_size
    )

    plt.ylabel(
        r'$H_0$',
        fontsize=label_size
    )

    plt.xticks(fontsize=tick_size)
    plt.yticks(fontsize=tick_size)

    plt.legend(fontsize=legend_size)

    plt.tight_layout(pad=2.5)

    plt.savefig(
        f'trace_H0_prior_{prior_choice}.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()

    # ======================================================
    # OMEGA_m0 TRACE PLOT
    # ======================================================

    plt.figure(figsize=(10, 6))

    for i, chain in enumerate(chains):

        startH, startW = initial_points[i]

        plt.plot(
            chain[:, 1],
            color=colors[i],
            linewidth=0.8,
            alpha=0.9,
            label=rf'Chain {i+1}: $\Omega_{{m0}}={startW}$'
        )

        plt.scatter(
            0,
            chain[0,1],
            s=250,
            color=colors[i],
            marker='*',
            edgecolor='black',
            linewidth=1.3,
            zorder=10
        )

        plt.annotate(
            f'Start {i+1}',
            xy=(0, chain[0,1]),
            xytext=(25, 15 - 18*i),
            textcoords='offset points',
            fontsize=14
        )

    plt.title(
        rf'Trace Plot for $\Omega_{{m0}}$ (Prior {prior_choice})',
        fontsize=title_size
    )

    plt.xlabel(
        'Iteration',
        fontsize=label_size
    )

    plt.ylabel(
        r'$\Omega_{m0}$',
        fontsize=label_size
    )

    plt.xticks(fontsize=tick_size)
    plt.yticks(fontsize=tick_size)

    plt.legend(fontsize=legend_size)

    plt.tight_layout(pad=2.5)

    plt.savefig(
        f'trace_Omegam_prior_{prior_choice}.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()


def posterior_plots(chains, prior_choice,acceptance_rates):

    all_samples = np.vstack(chains)

    Hsamples = all_samples[:, 0]
    Wsamples = all_samples[:, 1]
    
    macc=np.mean(acceptance_rates)

    H_mean, H_std = np.mean(Hsamples), np.std(Hsamples)
    W_mean, W_std = np.mean(Wsamples), np.std(Wsamples)

    chisq_min = chisq(H_mean, W_mean)

    l1 = chisq_min + 2.30
    l2 = chisq_min + 6.17

    H_range = np.linspace(H_mean - 8 * H_std,H_mean + 8 * H_std,500)

    W_range = np.linspace(W_mean - 8 * W_std,W_mean + 8 * W_std,500)

    Hgrid, Wgrid = np.meshgrid(H_range,W_range)

    chisq_values = np.zeros(Hgrid.shape)

    for i in range(len(W_range)):
        for j in range(len(H_range)):
            chisq_values[i, j] = chisq(
                H_range[j],
                W_range[i]
            )

    pdfH = stats.norm.pdf(H_range, H_mean,H_std)

    pdfW = stats.norm.pdf(W_range,W_mean,W_std)

    title_size = 22
    label_size = 20
    tick_size = 17
    legend_size = 20

    fig = plt.figure(figsize=(15, 12))

    # ======================================================
    # TOP LEFT : OMEGA_m POSTERIOR
    # ======================================================

    ax1 = plt.subplot2grid((2, 2),(0, 0))

    ax1.hist(
        Wsamples,
        bins=50,
        density=True,
        alpha=0.35,
        color='forestgreen',
        edgecolor='darkgreen',
        linewidth=1
    )

    ax1.plot(
        W_range,
        pdfW,
        color='green',
        linewidth=1.5
    )

    ax1.fill_between(
        W_range,
        pdfW,
        color='limegreen',
        alpha=0.25
    )

    ax1.axvline(
        W_mean,
        color='red',
        linestyle='--',
        linewidth=2.5,
        label='MAP Estimate'
    )

    ax1.set_title(
        r'Posterior Distribution of $\Omega_{m0}$',
        fontsize=title_size
    )

    ax1.set_xlabel(
        r'$\Omega_{m0}$',
        fontsize=label_size
    )

    ax1.set_ylabel(
        'Density',
        fontsize=label_size
    )

    ax1.tick_params(
        axis='both',
        labelsize=tick_size
    )

    ax1.legend(
        fontsize=legend_size
    )

    # ======================================================
    # EMPTY PANEL (CORNER STYLE)
    # ======================================================

    ax2 = plt.subplot2grid(
        (2, 2),
        (0, 1)
    )

    ax2.axis('off')
    summary_text = (
        rf'$H_0 = {H_mean:.3f} \pm {H_std:.3f}$'
        + '\n\n'
        + rf'$\Omega_{{m0}} = {W_mean:.4f} \pm {W_std:.4f}$'
        + '\n\n'
        + rf'Acceptance rate = {macc:.4f}'
        + '\n\n'
        + rf'Prior Choice = {prior_choice}'
    )

    ax2.axis('off')

    ax2.text(
    0.08,
    0.92,
    summary_text,
    fontsize=22,
    transform=ax2.transAxes,
    verticalalignment='top',
    bbox=dict(
        facecolor='whitesmoke',
        edgecolor='black',
        linewidth=1.5,
        boxstyle='square,pad=0.6'
    )
    )

    # ======================================================
    # BOTTOM LEFT : JOINT POSTERIOR
    # ======================================================

    ax3 = plt.subplot2grid(
        (2, 2),
        (1, 0)
    )

    ax3.scatter(
        Hsamples,
        Wsamples,
        s=6,
        alpha=0.2,
        color='lightsteelblue',
        edgecolors='none'
    )

    ax3.contour(
        Hgrid,
        Wgrid,
        chisq_values,
        levels=[l1, l2],
        colors='black',
        linewidths=2
    )

    ax3.plot(
        H_mean,
        W_mean,
        '*',
        color='black',
        markersize=16,
        label='MAP Estimate'
    )

    ax3.set_title(
        'Joint Posterior Distribution',
        fontsize=title_size
    )

    ax3.set_xlabel(
        r'$H_0$',
        fontsize=label_size
    )

    ax3.set_ylabel(
        r'$\Omega_{m0}$',
        fontsize=label_size
    )

    ax3.tick_params(
        axis='both',
        labelsize=tick_size
    )

    ax3.legend(
        fontsize=legend_size
    )

    # ======================================================
    # BOTTOM RIGHT : H0 POSTERIOR
    # ======================================================

    ax4 = plt.subplot2grid(
        (2, 2),
        (1, 1)
    )

    ax4.hist(
        Hsamples,
        bins=50,
        density=True,
        alpha=0.35,
        color='royalblue',
        edgecolor='navy',
        linewidth=1
    )

    ax4.plot(
        H_range,
        pdfH,
        color='blue',
        linewidth=1.5
    )

    ax4.fill_between(
        H_range,
        pdfH,
        color='cornflowerblue',
        alpha=0.25
    )

    ax4.axvline(
        H_mean,
        color='red',
        linestyle='--',
        linewidth=2.5,
        label='MAP Estimate'
    )

    ax4.set_title(
        r'Posterior Distribution of $H_0$',
        fontsize=title_size
    )

    ax4.set_xlabel(
        r'$H_0$',
        fontsize=label_size
    )

    ax4.set_ylabel(
        'Density',
        fontsize=label_size
    )

    ax4.tick_params(
        axis='both',
        labelsize=tick_size
    )

    ax4.legend(
        fontsize=legend_size
    )

    plt.tight_layout()

    plt.savefig(
        f'posterior_prior_{prior_choice}.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()

    return (
        H_mean,
        H_std,
        W_mean,
        W_std
    )


# ==========================================================
# MAIN DRIVER
# ==========================================================

summary = []

for prior_choice in [1,2,3,4,5]:

    print('\n' + '=' * 70)
    print(f'RUNNING PRIOR {prior_choice}')
    print('=' * 70)

    chains, acceptance_rates = run_multiple_chains(
        prior_choice
    )

    Rhat_H = gelman_rubin(
        chains,
        0
    )

    Rhat_W = gelman_rubin(
        chains,
        1
    )

    H_mean, H_std, W_mean, W_std = posterior_plots(
        chains,
        prior_choice,acceptance_rates
    )
    
    trace_plots(chains,prior_choice)
    
    summary.append([

        prior_choice,

        round(H_mean, 4),
        round(H_std, 4),

        round(W_mean, 4),
        round(W_std, 4),

        round(Rhat_H, 5),
        round(Rhat_W, 5),

        round(np.mean(acceptance_rates), 4)
    ])
    
# ==========================================================
# SUMMARY TABLE
# ==========================================================

summary_df = pd.DataFrame(

    summary,

    columns=[
        'Prior',
        'H0 Mean',
        'H0 Std',
        'Omega_m Mean',
        'Omega_m Std',
        'Rhat H0',
        'Rhat Omega_m',
        'Acceptance'
    ]
)

print('\n' + '=' * 80)
print('FINAL SUMMARY TABLE')
print('=' * 80)

print(summary_df.to_string(index=False))