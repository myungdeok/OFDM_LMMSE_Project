import numpy as np


def ls_at_pilots(Y_pilot: np.ndarray, pilot_value: complex) -> np.ndarray:
    """Ước lượng LS tại các pilot: H = Y / Xp."""
    return Y_pilot / pilot_value


def linear_interp_matrix(pilot_idx: np.ndarray, n_fft: int) -> np.ndarray:
    """Ma trận nội suy tuyến tính (n_fft x P) từ các pilot ra mọi sóng mang con."""
    P = len(pilot_idx)
    A = np.zeros((n_fft, P))
    ext = np.append(pilot_idx, pilot_idx[0] + n_fft)
    for k in range(n_fft):
        kk = k if k >= pilot_idx[0] else k + n_fft
        a = min(np.searchsorted(ext, kk, side="right") - 1, P - 1)
        t = (kk - ext[a]) / (ext[a + 1] - ext[a])
        A[k, a] += 1 - t
        A[k, (a + 1) % P] += t
    return A


def ls_estimate(Y_pilot: np.ndarray, pilot_value: complex, interp: np.ndarray) -> np.ndarray:
    """Ước lượng kênh LS + nội suy tuyến tính. Trả về H (B, n_fft)."""
    return ls_at_pilots(Y_pilot, pilot_value) @ interp.T


def channel_correlation(pdp: np.ndarray, rows: np.ndarray, cols: np.ndarray, n_fft: int) -> np.ndarray:
    """Ma trận tương quan kênh R[k, m] = E{H[k] H*[m]}, tính từ PDP."""
    diff = rows[:, None] - cols[None, :]
    l = np.arange(len(pdp))
    return np.sum(pdp[None, None, :] * np.exp(-2j * np.pi * diff[..., None] * l / n_fft), axis=-1)


def lmmse_matrix(pdp: np.ndarray, pilot_idx: np.ndarray, n_fft: int,
                 n0: float, pilot_value: complex) -> np.ndarray:
    """Ma trận LMMSE (n_fft x P): W = R_dp (R_pp + N0/|Xp|^2 I)^-1."""
    R_pp = channel_correlation(pdp, pilot_idx, pilot_idx, n_fft)
    R_dp = channel_correlation(pdp, np.arange(n_fft), pilot_idx, n_fft)
    M = R_pp + (n0 / abs(pilot_value) ** 2) * np.eye(len(pilot_idx))
    return np.linalg.solve(M.conj().T, R_dp.conj().T).conj().T


def lmmse_estimate(Y_pilot: np.ndarray, pilot_value: complex, W: np.ndarray) -> np.ndarray:
    """Ước lượng kênh LMMSE. Trả về H (B, n_fft)."""
    return ls_at_pilots(Y_pilot, pilot_value) @ W.T


def estimation_error_variance(A: np.ndarray, pdp: np.ndarray, pilot_idx: np.ndarray,
                              n_fft: int, n0: float, pilot_value: complex) -> np.ndarray:
    """Phương sai sai số ước lượng kênh trên từng sóng mang con (A là ma trận nội suy LS hoặc W)."""
    R_pp = channel_correlation(pdp, pilot_idx, pilot_idx, n_fft)
    R_pd = channel_correlation(pdp, pilot_idx, np.arange(n_fft), n_fft)
    signal = np.sum((A @ R_pp) * A.conj(), axis=1)
    noise = n0 / abs(pilot_value) ** 2 * np.sum(np.abs(A) ** 2, axis=1)
    cross = np.sum(A * R_pd.T, axis=1)
    return np.real(signal + noise - 2 * cross.real + np.sum(pdp))
