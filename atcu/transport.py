"""Change of basis for a linear fast readout with row features."""
import torch as t


@t.no_grad()
def carry(state, transform):
    """For h_new = h_old T, transport the dual weights and second moments."""
    w, c = state
    return t.linalg.solve(transform, w.T).T, transform.T @ c @ transform


@t.no_grad()
def align(before, after):
    return t.linalg.lstsq(before, after, driver="gelsd").solution
