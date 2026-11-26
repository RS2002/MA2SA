"""Gaussian perturb-and-MAP for the ride dispatcher."""

import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def sample_matching(mean, available, sigma, noise=None):
    """Match as many available drivers to real orders as possible."""
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    n_drivers, n_orders = mean.shape
    assignment = [None] * n_drivers
    active = available.nonzero(as_tuple=True)[0]
    if n_orders == 0 or not active.numel():
        return assignment, None

    active_mean = mean.index_select(0, active)
    with torch.no_grad():
        if noise is not None:
            noise = noise.index_select(0, active)
        elif sigma and active_mean.numel() > 1:
            noise = torch.randn_like(active_mean)
        utilities = active_mean.detach()
        if noise is not None:
            utilities = utilities + sigma * noise
        cost = -utilities.cpu().numpy().astype(np.float64)
        rows, columns = linear_sum_assignment(cost)
        driver_ids = active.cpu().tolist()
        for row, col in zip(rows, columns):
            assignment[driver_ids[row]] = int(col)
    if noise is None:
        return assignment, None
    # Every matching exhausts the smaller side of the available-driver/order
    # graph. Offsets along that side cannot change the selected matching.
    centered_noise = noise
    if len(active) <= n_orders:
        centered_noise = centered_noise - centered_noise.mean(dim=1, keepdim=True)
    if n_orders <= len(active):
        centered_noise = centered_noise - centered_noise.mean(dim=0, keepdim=True)
    score = (centered_noise * active_mean).sum() / sigma
    return assignment, score
