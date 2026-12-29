import numpy as np


def deriv_and_rmin(f, x_grid, h=1e-6):
  x = np.asarray(x_grid, dtype=float)
  df = (f(x + h) - f(x - h)) / (2 * h)
  rmin_idx = np.where((df[:-1] < 0) & (df[1:] > 0))[0]
  rmin_x = x[rmin_idx]
  rmin_y = f(rmin_x)

  return df, rmin_x, rmin_y
