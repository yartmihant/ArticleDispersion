import csv
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROCESS_CFG: Dict[str, Any] = {
    "input": {
        "npz_dir": os.path.join(os.path.dirname(__file__), "research_lamb_wave_highorder_mesh_n_k_kim_npz"),
        "glob_prefix": "run_",
    },
    "output": {
        "dir": os.path.join(os.path.dirname(__file__), "research_lamb_wave_highorder_mesh_n_k_kim_post"),
        "summary_csv": "summary_table.csv",
    },
    "energy": {
        # Requested target from user statement.
        "delta_time_target": 0.03,
    },
    "analytic": {
        "t_target": 0.15,
        "window_cycles": 4.0,
        "x_min": 0.0,
        "x_max": 360.0,
        "dr": 1.0,
        "n_u": 1800,
        "r_eps": 1e-6,
        "eps": 1e-15,
        "cp": 1800.0,
        "f0": 30.0,
        "rho": 2000.0,
        "x0": 0.0,
        "t0": None,
    },
    "dispersion": {
        "v_min": 0.0,
        "v_max": 3000.0,
        "v_steps": 360,
        "f_max": 360.0,
        "sensor_stride": 1,
        "max_freq_bins": 0,
    },
}


def _mkdir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _load_runs(npz_dir: str, prefix: str) -> Dict[Tuple[int, int, int], Dict[str, Any]]:
    out: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    files = sorted(
        [
            os.path.join(npz_dir, fn)
            for fn in os.listdir(npz_dir)
            if fn.startswith(prefix) and fn.endswith(".npz")
        ]
    )
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            n_value = int(np.asarray(data["N"]).reshape(-1)[0])
            k_value = int(np.asarray(data["K"]).reshape(-1)[0])
            kim_value = int(np.asarray(data["KIM"]).reshape(-1)[0])
            key = (n_value, k_value, kim_value)
            out[key] = {
                "path": path,
                "N": n_value,
                "K": k_value,
                "KIM": kim_value,
                "dt": float(np.asarray(data["dt"]).reshape(-1)[0]),
                "runtime_wall_s": float(np.asarray(data["runtime_wall_s"]).reshape(-1)[0]),
                "runtime_wall_over_dt": float(np.asarray(data["runtime_wall_over_dt"]).reshape(-1)[0]),
                "energy_times": np.asarray(data["energy_times"], dtype=float),
                "energy_H": np.asarray(data["energy_H"], dtype=float),
                "energy_L": np.asarray(data["energy_L"], dtype=float),
                "seismo_x": np.asarray(data["seismo_x"], dtype=float),
                "seismo_times": np.asarray(data["seismo_times"], dtype=float),
                "seismo_vx": np.asarray(data["seismo_vx"], dtype=float),
                "seismo_vy": np.asarray(data["seismo_vy"], dtype=float),
                "zone_lb_coords": np.asarray(data["zone_lb_coords"], dtype=float),
                "zone_lb_times": np.asarray(data["zone_lb_times"], dtype=float),
                "zone_lb_hs_abs_frames": np.asarray(data["zone_lb_hs_abs_frames"], dtype=float),
                "zone_lb_hs_abs_max": np.asarray(data["zone_lb_hs_abs_max"], dtype=float),
                "zone_lb_h_sum": np.asarray(data["zone_lb_h_sum"], dtype=float),
                "zone_rb_coords": np.asarray(data["zone_rb_coords"], dtype=float),
                "zone_rb_times": np.asarray(data["zone_rb_times"], dtype=float),
                "zone_rb_hs_abs_frames": np.asarray(data["zone_rb_hs_abs_frames"], dtype=float),
                "zone_rb_hs_abs_max": np.asarray(data["zone_rb_hs_abs_max"], dtype=float),
                "zone_rb_h_sum": np.asarray(data["zone_rb_h_sum"], dtype=float),
            }
    return out


def _nearest_at_time(times: np.ndarray, values: np.ndarray, t_target: float) -> float:
    if times.size == 0 or values.size == 0:
        return float("nan")
    idx = int(np.argmin(np.abs(times - float(t_target))))
    return float(values[idx])


def _ensure_nonempty_ylim(y: np.ndarray) -> Tuple[float, float]:
    if y.size == 0 or not np.isfinite(y).any():
        return -1.0, 1.0
    y_min = float(np.nanmin(y))
    y_max = float(np.nanmax(y))
    if y_max <= y_min:
        pad = max(1e-12, 0.1 * max(1.0, abs(y_max)))
        return y_min - pad, y_max + pad
    pad = 0.08 * (y_max - y_min)
    return y_min - pad, y_max + pad


def _compute_dispersion_image(
    times: np.ndarray,
    data_vals: np.ndarray,
    sensor_x: np.ndarray,
    cfg: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    times = np.asarray(times, dtype=np.float64)
    data = np.asarray(data_vals, dtype=np.float32)
    x = np.asarray(sensor_x, dtype=np.float64)
    if times.size < 4 or data.ndim != 2 or x.ndim != 1:
        return None, None, None
    if data.shape[0] != times.size or data.shape[1] != x.size:
        return None, None, None

    order = np.argsort(x)
    x = x[order]
    data = data[:, order]

    sensor_stride = max(1, int(cfg.get("sensor_stride", 1)))
    if sensor_stride > 1:
        x = x[::sensor_stride]
        data = data[:, ::sensor_stride]
    if x.size < 2:
        return None, None, None

    data = data - np.mean(data, axis=0, keepdims=True)
    dt = float(np.median(np.diff(times)))
    if not np.isfinite(dt) or dt <= 1e-12:
        return None, None, None
    x = x - float(x[0])

    f_max = float(cfg.get("f_max", 360.0))
    v_min = float(cfg.get("v_min", 0.0))
    v_max = float(cfg.get("v_max", 3000.0))
    v_steps = max(8, int(cfg.get("v_steps", 360)))
    max_freq_bins = max(0, int(cfg.get("max_freq_bins", 0)))
    if v_max <= v_min:
        return None, None, None

    freqs = np.fft.rfftfreq(times.size, dt)
    spec = np.fft.rfft(data, axis=0).astype(np.complex64, copy=False)
    mask_f = (freqs > 0.0) & (freqs <= f_max)
    freqs = freqs[mask_f]
    spec = spec[mask_f, :]
    if freqs.size == 0:
        return None, None, None
    if max_freq_bins > 0 and freqs.size > max_freq_bins:
        freqs = freqs[:max_freq_bins]
        spec = spec[:max_freq_bins, :]

    vs = np.linspace(v_min, v_max, v_steps, dtype=np.float32)
    image = np.zeros((freqs.size, vs.size), dtype=np.float32)
    phase_base = (2.0 * np.pi) * freqs[:, None].astype(np.float32) * x[None, :].astype(np.float32)
    for i, v in enumerate(vs):
        if v <= 1e-12:
            continue
        shift = np.exp(1j * (phase_base / np.float32(v))).astype(np.complex64, copy=False)
        stack = np.sum(spec * shift, axis=1, dtype=np.complex64)
        image[:, i] = np.abs(stack)
    vmax = float(np.nanmax(image)) if image.size else 0.0
    if vmax > 0.0 and np.isfinite(vmax):
        image /= vmax
    return freqs.astype(np.float32), vs, image


def ricker(t, f0, t0=None):
    if t0 is None:
        t0 = 1.0 / max(1e-12, float(f0))
    tau = np.pi * float(f0) * (t - float(t0))
    return (1.0 - 2.0 * tau * tau) * np.exp(-(tau * tau))


def ricker_dt(t, f0, t0=None):
    if t0 is None:
        t0 = 1.0 / max(1e-12, float(f0))
    a = np.pi * float(f0)
    tau = a * (t - float(t0))
    dp_dtau = (-6.0 * tau + 4.0 * tau**3) * np.exp(-(tau**2))
    return dp_dtau * a


def phi_dot_strict_scalar(r, t, cp, f0, rho, t0=None, c_scale=1.0, n_u=1800, r_eps=1e-6, eps=1e-15):
    r = float(r)
    if r < r_eps:
        r = r_eps
    a = r / float(cp)
    if t <= a:
        return 0.0
    denom = float(np.sqrt(max(t * t - a * a, eps)))
    front = float(ricker(t - a, f0, t0=t0)) / denom
    u_max = float(np.arccosh(t / a))
    u = np.linspace(0.0, u_max, int(n_u), dtype=float)
    s = a * np.cosh(u)
    integ = float(np.trapezoid(ricker_dt(t - s, f0, t0=t0), u))
    return (float(c_scale) / float(rho)) * (1.0 / (2.0 * float(np.pi) * float(cp))) * (front + integ)


def strict_vx_snapshot(
    x,
    t,
    cp,
    f0,
    rho,
    *,
    x0=0.0,
    t0=None,
    c_scale=1.0,
    dr=1.0,
    n_u=1800,
    r_eps=1e-6,
    eps=1e-15,
):
    x = np.asarray(x, dtype=float)
    r = np.abs(x - float(x0))
    rp = r + float(dr)
    rm = np.maximum(r - float(dr), float(r_eps))
    phi_p = np.empty_like(rp, dtype=float)
    phi_m = np.empty_like(rm, dtype=float)
    for i in range(rp.size):
        phi_p[i] = phi_dot_strict_scalar(
            float(rp[i]),
            float(t),
            float(cp),
            float(f0),
            float(rho),
            t0=t0,
            c_scale=float(c_scale),
            n_u=int(n_u),
            r_eps=float(r_eps),
            eps=float(eps),
        )
        phi_m[i] = phi_dot_strict_scalar(
            float(rm[i]),
            float(t),
            float(cp),
            float(f0),
            float(rho),
            t0=t0,
            c_scale=float(c_scale),
            n_u=int(n_u),
            r_eps=float(r_eps),
            eps=float(eps),
        )
    v_r = (phi_p - phi_m) / (2.0 * float(dr))
    sgn = np.sign(x - float(x0))
    sgn[sgn == 0.0] = 1.0
    return sgn * v_r


def shape_correlation_with_strict(
    vx_num,
    x,
    t,
    cp,
    f0,
    rho,
    *,
    x0=0.0,
    t0=None,
    window_cycles=4.0,
    x_min=0.0,
    x_max=360.0,
    dr=1.0,
    n_u=1800,
    r_eps=1e-6,
    eps=1e-15,
):
    vx_num = np.asarray(vx_num, dtype=float)
    x = np.asarray(x, dtype=float)
    t0_eff = 1.0 / max(1e-12, float(f0)) if t0 is None else float(t0)
    r = np.abs(x - float(x0))
    tau = float(t) - r / float(cp) - t0_eff
    dt_win = float(window_cycles) / max(1e-30, float(f0))
    mask = (np.abs(tau) <= dt_win)
    mask &= (x >= float(x_min))
    mask &= (x <= float(x_max))
    if not np.any(mask):
        return 0.0

    vx_an_shape = strict_vx_snapshot(
        x,
        t,
        cp,
        f0,
        rho,
        x0=float(x0),
        t0=t0,
        c_scale=1.0,
        dr=float(dr),
        n_u=int(n_u),
        r_eps=float(r_eps),
        eps=float(eps),
    )
    num_max = float(np.max(np.abs(vx_num[mask])))
    an_max = float(np.max(np.abs(vx_an_shape[mask])))
    c_max = num_max / (an_max + float(eps))

    a = (c_max * vx_an_shape)[mask]
    b = vx_num[mask]
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0)) + float(eps)
    return float(np.dot(a0, b0) / denom)


def _plot_energy(run: Dict[str, Any], out_dir: str) -> None:
    n_value, k_value, kim_value = run["N"], run["K"], run["KIM"]
    t = run["energy_times"]
    h = run["energy_H"]
    l = run["energy_L"]
    fig, axs = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    axs[0].plot(t, h, color="tab:green", linewidth=1.5)
    axs[0].set_title(f"H(t), N={n_value}, K={k_value}, KIM={kim_value}")
    axs[0].set_xlabel("t")
    axs[0].set_ylabel("H")
    axs[0].grid(True, alpha=0.3)
    axs[0].set_ylim(*_ensure_nonempty_ylim(h))
    axs[1].plot(t, l, color="tab:purple", linewidth=1.5)
    axs[1].set_title(f"L(t), N={n_value}, K={k_value}, KIM={kim_value}")
    axs[1].set_xlabel("t")
    axs[1].set_ylabel("L")
    axs[1].grid(True, alpha=0.3)
    axs[1].set_ylim(*_ensure_nonempty_ylim(l))
    fig.savefig(os.path.join(out_dir, f"energy_HL_N{n_value:02d}_K{k_value:02d}_KIM{kim_value}.png"), dpi=150)
    plt.close(fig)


def _plot_energy_delta(run0: Dict[str, Any], run1: Dict[str, Any], out_dir: str) -> Tuple[float, float]:
    n_value, k_value = run0["N"], run0["K"]
    t0 = run0["energy_times"]
    t1 = run1["energy_times"]
    common_t = t0 if t0.size <= t1.size else t1
    h0 = run0["energy_H"]
    h1 = run1["energy_H"]
    l0 = run0["energy_L"]
    l1 = run1["energy_L"]
    if common_t.size == 0:
        return float("nan"), float("nan")
    h0_i = np.interp(common_t, t0, h0) if t0.size else np.full_like(common_t, np.nan)
    h1_i = np.interp(common_t, t1, h1) if t1.size else np.full_like(common_t, np.nan)
    l0_i = np.interp(common_t, t0, l0) if t0.size else np.full_like(common_t, np.nan)
    l1_i = np.interp(common_t, t1, l1) if t1.size else np.full_like(common_t, np.nan)
    d_h = h1_i - h0_i
    d_l = l1_i - l0_i

    fig, axs = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    axs[0].plot(common_t, d_h, color="tab:red", linewidth=1.5)
    axs[0].set_title(f"Delta H = H(KIM=1)-H(KIM=0), N={n_value}, K={k_value}")
    axs[0].set_xlabel("t")
    axs[0].set_ylabel("Delta H")
    axs[0].grid(True, alpha=0.3)
    axs[0].set_ylim(*_ensure_nonempty_ylim(d_h))
    axs[1].plot(common_t, d_l, color="tab:blue", linewidth=1.5)
    axs[1].set_title(f"Delta L = L(KIM=1)-L(KIM=0), N={n_value}, K={k_value}")
    axs[1].set_xlabel("t")
    axs[1].set_ylabel("Delta L")
    axs[1].grid(True, alpha=0.3)
    axs[1].set_ylim(*_ensure_nonempty_ylim(d_l))
    fig.savefig(os.path.join(out_dir, f"energy_delta_N{n_value:02d}_K{k_value:02d}.png"), dpi=150)
    plt.close(fig)

    t_target = float(PROCESS_CFG["energy"]["delta_time_target"])
    delta_h_t_target = _nearest_at_time(common_t, d_h, t_target)
    delta_l_t_target = _nearest_at_time(common_t, d_l, t_target)
    return float(delta_h_t_target), float(delta_l_t_target)


def _plot_seismo(run: Dict[str, Any], out_dir: str) -> None:
    n_value, k_value, kim_value = run["N"], run["K"], run["KIM"]
    t = run["seismo_times"]
    x = run["seismo_x"]
    vx = run["seismo_vx"]
    fig, ax = plt.subplots(1, 1, figsize=(10, 4), constrained_layout=True)
    if t.size and x.size and vx.size:
        im = ax.imshow(
            vx,
            origin="lower",
            aspect="auto",
            extent=[float(np.min(x)), float(np.max(x)), float(t[0]), float(t[-1])],
            cmap="RdBu",
            vmin=-0.001,
            vmax=0.001,
        )
        plt.colorbar(im, ax=ax, label="VX")
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(f"Seismogram VX(x,t), N={n_value}, K={k_value}, KIM={kim_value}")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    fig.savefig(os.path.join(out_dir, f"seismo_vx_N{n_value:02d}_K{k_value:02d}_KIM{kim_value}.png"), dpi=150)
    plt.close(fig)


def _plot_dispersion(run: Dict[str, Any], out_dir: str) -> None:
    n_value, k_value, kim_value = run["N"], run["K"], run["KIM"]
    t = run["seismo_times"]
    x = run["seismo_x"]
    vx = run["seismo_vx"]
    vy = run["seismo_vy"]
    vmag = np.sqrt(vx * vx + vy * vy)
    freqs, vs, image = _compute_dispersion_image(t, vmag, x, PROCESS_CFG["dispersion"])
    fig, ax = plt.subplots(1, 1, figsize=(9, 5), constrained_layout=True)
    if image is not None and freqs is not None and vs is not None and image.size:
        im = ax.imshow(
            image.T,
            origin="lower",
            aspect="auto",
            extent=[float(freqs[0]), float(freqs[-1]), float(vs[0]), float(vs[-1])],
            cmap="jet",
            interpolation="bilinear",
        )
        plt.colorbar(im, ax=ax, label="Amplitude")
    else:
        ax.text(0.5, 0.5, "Not enough data", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(f"Dispersion |v|(f,v), N={n_value}, K={k_value}, KIM={kim_value}")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Phase velocity (m/s)")
    fig.savefig(os.path.join(out_dir, f"dispersion_v_N{n_value:02d}_K{k_value:02d}_KIM{kim_value}.png"), dpi=150)
    plt.close(fig)


def _plot_analytic_compare(run: Dict[str, Any], out_dir: str) -> float:
    n_value, k_value, kim_value = run["N"], run["K"], run["KIM"]
    x = run["seismo_x"]
    t_arr = run["seismo_times"]
    vx = run["seismo_vx"]
    cfg = PROCESS_CFG["analytic"]
    if t_arr.size == 0 or vx.size == 0:
        return float("nan")

    t_target = float(cfg["t_target"])
    idx = int(np.argmin(np.abs(t_arr - t_target)))
    t_used = float(t_arr[idx])
    vx_num = vx[idx, :].astype(float)
    corr = shape_correlation_with_strict(
        vx_num,
        x,
        t_used,
        float(cfg["cp"]),
        float(cfg["f0"]),
        float(cfg["rho"]),
        x0=float(cfg["x0"]),
        t0=cfg["t0"],
        window_cycles=float(cfg["window_cycles"]),
        x_min=float(cfg["x_min"]),
        x_max=float(cfg["x_max"]),
        dr=float(cfg["dr"]),
        n_u=int(cfg["n_u"]),
        r_eps=float(cfg["r_eps"]),
        eps=float(cfg["eps"]),
    )
    vx_an = strict_vx_snapshot(
        x,
        t_used,
        float(cfg["cp"]),
        float(cfg["f0"]),
        float(cfg["rho"]),
        x0=float(cfg["x0"]),
        t0=cfg["t0"],
        c_scale=1.0,
        dr=float(cfg["dr"]),
        n_u=int(cfg["n_u"]),
        r_eps=float(cfg["r_eps"]),
        eps=float(cfg["eps"]),
    )
    num_max = float(np.max(np.abs(vx_num))) if vx_num.size else 0.0
    an_max = float(np.max(np.abs(vx_an))) if vx_an.size else 0.0
    scale = num_max / (an_max + float(cfg["eps"])) if an_max > 0.0 else 1.0

    fig, ax = plt.subplots(1, 1, figsize=(10, 4), constrained_layout=True)
    ax.plot(x, vx_num, color="tab:blue", linewidth=1.3, label="numerical VX")
    ax.plot(x, scale * vx_an, color="tab:red", linewidth=1.2, linestyle="--", label="analytical VX (scaled)")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("VX")
    ax.set_title(
        f"VX(x) @ t~0.15, N={n_value}, K={k_value}, KIM={kim_value}, "
        f"t_used={t_used:.6f}, corr={corr:.6f}"
    )
    ax.legend(loc="upper right")
    fig.savefig(os.path.join(out_dir, f"vx_analytic_cmp_N{n_value:02d}_K{k_value:02d}_KIM{kim_value}.png"), dpi=150)
    plt.close(fig)
    return float(corr)


def _plot_zone(run: Dict[str, Any], out_dir: str) -> Dict[str, float]:
    n_value, k_value, kim_value = run["N"], run["K"], run["KIM"]
    zone_stats: Dict[str, float] = {}

    for zone_name in ("lb", "rb"):
        coords = run[f"zone_{zone_name}_coords"]
        t = run[f"zone_{zone_name}_times"]
        hs_frames = run[f"zone_{zone_name}_hs_abs_frames"]
        hs_max = run[f"zone_{zone_name}_hs_abs_max"]
        h_sum = run[f"zone_{zone_name}_h_sum"]

        last_hs = hs_frames[-1, :] if hs_frames.ndim == 2 and hs_frames.shape[0] > 0 else np.array([], dtype=float)
        zone_stats[f"{zone_name}_hs_max"] = float(np.nanmax(np.abs(hs_max))) if hs_max.size else float("nan")
        zone_stats[f"{zone_name}_h_sum"] = float(np.nanmax(np.abs(h_sum))) if h_sum.size else float("nan")

        fig_field, ax_field = plt.subplots(1, 1, figsize=(6, 5), constrained_layout=True)
        if coords.size and last_hs.size and coords.shape[0] == last_hs.size:
            sc = ax_field.scatter(
                coords[:, 0],
                coords[:, 1],
                c=last_hs,
                s=14,
                cmap="seismic",
                vmin=0.0,
                vmax=0.0001,
            )
            plt.colorbar(sc, ax=ax_field, label="|Hs|")
            ax_field.set_aspect("equal", adjustable="box")
        else:
            ax_field.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax_field.transAxes)
        ax_field.set_title(f"Zone {zone_name.upper()}: Hs at last zone time\nN={n_value}, K={k_value}, KIM={kim_value}")
        ax_field.set_xlabel("x")
        ax_field.set_ylabel("y")
        fig_field.savefig(
            os.path.join(out_dir, f"zone_{zone_name}_field_last_N{n_value:02d}_K{k_value:02d}_KIM{kim_value}.png"),
            dpi=150,
        )
        plt.close(fig_field)

        fig_curves, axs = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
        axs[0].plot(t, hs_max, color="tab:red", linewidth=1.4)
        axs[0].set_title(f"Zone {zone_name.upper()}: max|Hs|(t), N={n_value}, K={k_value}, KIM={kim_value}")
        axs[0].set_xlabel("t")
        axs[0].set_ylabel("max|Hs|")
        axs[0].grid(True, alpha=0.3)
        axs[0].set_ylim(*_ensure_nonempty_ylim(hs_max))
        axs[1].plot(t, h_sum, color="tab:blue", linewidth=1.4)
        axs[1].set_title(f"Zone {zone_name.upper()}: sum(H)(t), N={n_value}, K={k_value}, KIM={kim_value}")
        axs[1].set_xlabel("t")
        axs[1].set_ylabel("sum(H)")
        axs[1].grid(True, alpha=0.3)
        axs[1].set_ylim(*_ensure_nonempty_ylim(h_sum))
        fig_curves.savefig(
            os.path.join(out_dir, f"zone_{zone_name}_curves_N{n_value:02d}_K{k_value:02d}_KIM{kim_value}.png"),
            dpi=150,
        )
        plt.close(fig_curves)
    return zone_stats


def _plot_delta_h_vs_k_for_n(n_value: int, points: List[Tuple[int, float]], out_dir: str) -> None:
    if not points:
        return
    points_sorted = sorted(points, key=lambda it: it[0])
    ks = np.asarray([p[0] for p in points_sorted], dtype=int)
    vals = np.asarray([p[1] for p in points_sorted], dtype=float)
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5), constrained_layout=True)
    ax.plot(ks, vals, marker="o", color="tab:green", linewidth=1.4)
    ax.set_title(f"Delta H(KIM1-KIM0) @ t={PROCESS_CFG['energy']['delta_time_target']:.3f} vs K, N={n_value}")
    ax.set_xlabel("K")
    ax.set_ylabel("Delta H")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(ks)
    fig.savefig(os.path.join(out_dir, f"delta_H_t_target_vs_K_N{n_value:02d}.png"), dpi=150)
    plt.close(fig)


def _plot_delta_h_vs_n_for_k(k_value: int, points: List[Tuple[int, float]], out_dir: str) -> None:
    if not points:
        return
    points_sorted = sorted(points, key=lambda it: it[0])
    ns = np.asarray([p[0] for p in points_sorted], dtype=int)
    vals = np.asarray([p[1] for p in points_sorted], dtype=float)
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5), constrained_layout=True)
    ax.plot(ns, vals, marker="o", color="tab:orange", linewidth=1.4)
    ax.set_title(f"Delta H(KIM1-KIM0) @ t={PROCESS_CFG['energy']['delta_time_target']:.3f} vs N, K={k_value}")
    ax.set_xlabel("N")
    ax.set_ylabel("Delta H")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(ns)
    fig.savefig(os.path.join(out_dir, f"delta_H_t_target_vs_N_K{k_value:02d}.png"), dpi=150)
    plt.close(fig)


def _plot_runtime_vs_k_for_n(n_value: int, points: List[Tuple[int, float]], out_dir: str) -> None:
    if not points:
        return
    points_sorted = sorted(points, key=lambda it: it[0])
    ks = np.asarray([p[0] for p in points_sorted], dtype=int)
    vals = np.asarray([p[1] for p in points_sorted], dtype=float)
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5), constrained_layout=True)
    ax.plot(ks, vals, marker="o", color="tab:blue", linewidth=1.4)
    ax.set_title(f"Runtime vs K, N={n_value}")
    ax.set_xlabel("K")
    ax.set_ylabel("runtime (s)")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(ks)
    fig.savefig(os.path.join(out_dir, f"runtime_vs_K_N{n_value:02d}.png"), dpi=150)
    plt.close(fig)


def _plot_runtime_step_vs_k_for_n(n_value: int, points: List[Tuple[int, float]], out_dir: str) -> None:
    if not points:
        return
    points_sorted = sorted(points, key=lambda it: it[0])
    ks = np.asarray([p[0] for p in points_sorted], dtype=int)
    vals = np.asarray([p[1] for p in points_sorted], dtype=float)
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5), constrained_layout=True)
    ax.plot(ks, vals, marker="o", color="tab:purple", linewidth=1.4)
    ax.set_title(f"Runtime per step vs K, N={n_value}")
    ax.set_xlabel("K")
    ax.set_ylabel("runtime_step (s/step)")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(ks)
    fig.savefig(os.path.join(out_dir, f"runtime_step_vs_K_N{n_value:02d}.png"), dpi=150)
    plt.close(fig)


def _plot_runtime_vs_n_for_k(k_value: int, points: List[Tuple[int, float]], out_dir: str) -> None:
    if not points:
        return
    points_sorted = sorted(points, key=lambda it: it[0])
    ns = np.asarray([p[0] for p in points_sorted], dtype=int)
    vals = np.asarray([p[1] for p in points_sorted], dtype=float)
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5), constrained_layout=True)
    ax.plot(ns, vals, marker="o", color="tab:green", linewidth=1.4)
    ax.set_title(f"Runtime vs N, K={k_value}")
    ax.set_xlabel("N")
    ax.set_ylabel("runtime (s)")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(ns)
    fig.savefig(os.path.join(out_dir, f"runtime_vs_N_K{k_value:02d}.png"), dpi=150)
    plt.close(fig)


def _plot_runtime_step_vs_n_for_k(k_value: int, points: List[Tuple[int, float]], out_dir: str) -> None:
    if not points:
        return
    points_sorted = sorted(points, key=lambda it: it[0])
    ns = np.asarray([p[0] for p in points_sorted], dtype=int)
    vals = np.asarray([p[1] for p in points_sorted], dtype=float)
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5), constrained_layout=True)
    ax.plot(ns, vals, marker="o", color="tab:orange", linewidth=1.4)
    ax.set_title(f"Runtime per step vs N, K={k_value}")
    ax.set_xlabel("N")
    ax.set_ylabel("runtime_step (s/step)")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(ns)
    fig.savefig(os.path.join(out_dir, f"runtime_step_vs_N_K{k_value:02d}.png"), dpi=150)
    plt.close(fig)


def _plot_heatmap_nk(
    values_by_nk: Dict[Tuple[int, int], float],
    *,
    out_path: str,
    title: str,
    cbar_label: str,
) -> None:
    if not values_by_nk:
        return
    ns = sorted({int(nk[0]) for nk in values_by_nk.keys()})
    ks = sorted({int(nk[1]) for nk in values_by_nk.keys()})
    if not ns or not ks:
        return

    grid = np.full((len(ns), len(ks)), np.nan, dtype=float)
    n_to_i = {n: i for i, n in enumerate(ns)}
    k_to_j = {k: j for j, k in enumerate(ks)}
    for (n_value, k_value), val in values_by_nk.items():
        if np.isfinite(val):
            grid[n_to_i[int(n_value)], k_to_j[int(k_value)]] = float(val)

    fig, ax = plt.subplots(1, 1, figsize=(9, 5.5), constrained_layout=True)
    if np.isfinite(grid).any():
        im = ax.imshow(
            grid,
            origin="lower",
            aspect="auto",
            cmap="viridis",
            interpolation="nearest",
            extent=[float(min(ks)) - 0.5, float(max(ks)) + 0.5, float(min(ns)) - 0.5, float(max(ns)) + 0.5],
        )
        plt.colorbar(im, ax=ax, label=cbar_label)
    else:
        ax.text(0.5, 0.5, "No finite data", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(title)
    ax.set_xlabel("K")
    ax.set_ylabel("N")
    ax.set_xticks(ks)
    ax.set_yticks(ns)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> Dict[str, Any]:
    in_dir = str(PROCESS_CFG["input"]["npz_dir"])
    out_dir = _mkdir(str(PROCESS_CFG["output"]["dir"]))
    runs = _load_runs(in_dir, str(PROCESS_CFG["input"]["glob_prefix"]))
    if not runs:
        raise RuntimeError(f"No npz files found in {in_dir}")

    energy_dir = _mkdir(os.path.join(out_dir, "energy"))
    seismo_dir = _mkdir(os.path.join(out_dir, "seismo"))
    zone_dir = _mkdir(os.path.join(out_dir, "zone_energy"))
    runtime_dir = _mkdir(os.path.join(out_dir, "runtime"))
    summary_csv = os.path.join(out_dir, str(PROCESS_CFG["output"]["summary_csv"]))

    for run in runs.values():
        _plot_energy(run, _mkdir(os.path.join(energy_dir, "per_run_h_l")))
        _plot_seismo(run, _mkdir(os.path.join(seismo_dir, "per_run_seismograms")))
        _plot_dispersion(run, _mkdir(os.path.join(seismo_dir, "per_run_dispersion")))

    combo_keys = sorted({(k[0], k[1]) for k in runs.keys()})
    delta_h_t_target_by_n: Dict[int, List[Tuple[int, float]]] = {}
    delta_h_t_target_by_k: Dict[int, List[Tuple[int, float]]] = {}
    delta_h_t_target_by_nk: Dict[Tuple[int, int], float] = {}
    runtime_vs_k_by_n: Dict[int, List[Tuple[int, float]]] = {}
    runtime_step_vs_k_by_n: Dict[int, List[Tuple[int, float]]] = {}
    runtime_vs_n_by_k: Dict[int, List[Tuple[int, float]]] = {}
    runtime_step_vs_n_by_k: Dict[int, List[Tuple[int, float]]] = {}
    runtime_by_nk: Dict[Tuple[int, int], float] = {}
    runtime_step_by_nk: Dict[Tuple[int, int], float] = {}
    summary_rows: List[Dict[str, Any]] = []

    for n_value, k_value in combo_keys:
        run0 = runs.get((n_value, k_value, 0))
        run1 = runs.get((n_value, k_value, 1))

        row: Dict[str, Any] = {"N": n_value, "K": k_value}
        corr_kim0 = float("nan")
        corr_kim1 = float("nan")
        zone_stats_0: Dict[str, float] = {}
        zone_stats_1: Dict[str, float] = {}
        delta_h_t_target = float("nan")
        h_kim0 = float("nan")
        h_kim1 = float("nan")
        l_kim0 = float("nan")
        l_kim1 = float("nan")

        dt_value = float("nan")
        if run0 is not None:
            corr_kim0 = _plot_analytic_compare(run0, _mkdir(os.path.join(seismo_dir, "analytic_compare")))
            zone_stats_0 = _plot_zone(run0, _mkdir(os.path.join(zone_dir, "per_run_zone")))
            dt_value = float(run0["dt"])
            h_kim0 = float(run0["energy_H"][-1]) if run0["energy_H"].size else float("nan")
            l_kim0 = float(run0["energy_L"][-1]) if run0["energy_L"].size else float("nan")

        if run1 is not None:
            corr_kim1 = _plot_analytic_compare(run1, _mkdir(os.path.join(seismo_dir, "analytic_compare")))
            zone_stats_1 = _plot_zone(run1, _mkdir(os.path.join(zone_dir, "per_run_zone")))
            h_kim1 = float(run1["energy_H"][-1]) if run1["energy_H"].size else float("nan")
            l_kim1 = float(run1["energy_L"][-1]) if run1["energy_L"].size else float("nan")
            if not np.isfinite(dt_value):
                dt_value = float(run1["dt"])

        runtime_samples: List[float] = []
        if run0 is not None and np.isfinite(float(run0["runtime_wall_s"])):
            runtime_samples.append(float(run0["runtime_wall_s"]))
        if run1 is not None and np.isfinite(float(run1["runtime_wall_s"])):
            runtime_samples.append(float(run1["runtime_wall_s"]))
        runtime_avg = float(np.mean(runtime_samples)) if runtime_samples else float("nan")

        t_end = 0.3
        steps_value = int(t_end // dt_value) if np.isfinite(dt_value) and dt_value > 0.0 else 0
        runtime_step = (runtime_avg / float(steps_value)) if (steps_value > 0 and np.isfinite(runtime_avg)) else float("nan")

        row["dt"] = dt_value
        row["runtime_s"] = runtime_avg
        row["steps"] = int(steps_value) if steps_value > 0 else float("nan")
        row["runtime_step"] = runtime_step

        row["H_kim0"] = h_kim0
        row["H_kim1"] = h_kim1
        row["L_kim0"] = l_kim0
        row["L_kim1"] = l_kim1
        row["vx_corr_t015_kim0"] = corr_kim0
        row["vx_corr_t015_kim1"] = corr_kim1
        row["zone_lb_hs_max_kim0"] = zone_stats_0.get("lb_hs_max", float("nan"))
        row["zone_lb_h_sum_kim0"] = zone_stats_0.get("lb_h_sum", float("nan"))
        row["zone_rb_hs_max_kim0"] = zone_stats_0.get("rb_hs_max", float("nan"))
        row["zone_rb_h_sum_kim0"] = zone_stats_0.get("rb_h_sum", float("nan"))
        row["zone_lb_hs_max_kim1"] = zone_stats_1.get("lb_hs_max", float("nan"))
        row["zone_lb_h_sum_kim1"] = zone_stats_1.get("lb_h_sum", float("nan"))
        row["zone_rb_hs_max_kim1"] = zone_stats_1.get("rb_hs_max", float("nan"))
        row["zone_rb_h_sum_kim1"] = zone_stats_1.get("rb_h_sum", float("nan"))

        if np.isfinite(runtime_avg):
            runtime_vs_k_by_n.setdefault(n_value, []).append((k_value, runtime_avg))
            runtime_vs_n_by_k.setdefault(k_value, []).append((n_value, runtime_avg))
            runtime_by_nk[(n_value, k_value)] = float(runtime_avg)
        if np.isfinite(runtime_step):
            runtime_step_vs_k_by_n.setdefault(n_value, []).append((k_value, runtime_step))
            runtime_step_vs_n_by_k.setdefault(k_value, []).append((n_value, runtime_step))
            runtime_step_by_nk[(n_value, k_value)] = float(runtime_step)

        if run0 is not None and run1 is not None:
            delta_h_t_target, delta_l_t_target = _plot_energy_delta(
                run0,
                run1,
                _mkdir(os.path.join(energy_dir, "delta_per_nk")),
            )
            delta_h_t_target_by_n.setdefault(n_value, []).append((k_value, float(delta_h_t_target)))
            delta_h_t_target_by_k.setdefault(k_value, []).append((n_value, float(delta_h_t_target)))
            if np.isfinite(delta_h_t_target):
                delta_h_t_target_by_nk[(n_value, k_value)] = float(delta_h_t_target)
        summary_rows.append(row)

    for n_value, points in sorted(delta_h_t_target_by_n.items()):
        _plot_delta_h_vs_k_for_n(n_value, points, _mkdir(os.path.join(energy_dir, "delta_h_vs_k_by_n")))
    for k_value, points in sorted(delta_h_t_target_by_k.items()):
        _plot_delta_h_vs_n_for_k(k_value, points, _mkdir(os.path.join(energy_dir, "delta_h_vs_n_by_k")))
    for n_value, points in sorted(runtime_vs_k_by_n.items()):
        _plot_runtime_vs_k_for_n(n_value, points, _mkdir(os.path.join(runtime_dir, "runtime_vs_k_by_n")))
    for n_value, points in sorted(runtime_step_vs_k_by_n.items()):
        _plot_runtime_step_vs_k_for_n(n_value, points, _mkdir(os.path.join(runtime_dir, "runtime_step_vs_k_by_n")))
    for k_value, points in sorted(runtime_vs_n_by_k.items()):
        _plot_runtime_vs_n_for_k(k_value, points, _mkdir(os.path.join(runtime_dir, "runtime_vs_n_by_k")))
    for k_value, points in sorted(runtime_step_vs_n_by_k.items()):
        _plot_runtime_step_vs_n_for_k(k_value, points, _mkdir(os.path.join(runtime_dir, "runtime_step_vs_n_by_k")))
    _plot_heatmap_nk(
        delta_h_t_target_by_nk,
        out_path=os.path.join(_mkdir(os.path.join(energy_dir, "heatmaps")), "delta_H_t_target_heatmap_NK.png"),
        title=f"Delta H(KIM1-KIM0) @ t={PROCESS_CFG['energy']['delta_time_target']:.3f}: heatmap over (N,K)",
        cbar_label="Delta H",
    )
    _plot_heatmap_nk(
        runtime_by_nk,
        out_path=os.path.join(_mkdir(os.path.join(runtime_dir, "heatmaps")), "runtime_heatmap_NK.png"),
        title="Runtime mean over KIM in (N,K): heatmap",
        cbar_label="runtime (s)",
    )
    _plot_heatmap_nk(
        runtime_step_by_nk,
        out_path=os.path.join(_mkdir(os.path.join(runtime_dir, "heatmaps")), "runtime_step_heatmap_NK.png"),
        title="Runtime per step over (N,K): heatmap",
        cbar_label="runtime_step (s/step)",
    )

    header = [
        "N",
        "K",
        "dt",
        "runtime_s",
        "steps",
        "runtime_step",
        "H_kim0",
        "H_kim1",
        "L_kim0",
        "L_kim1",
        "vx_corr_t015_kim0",
        "vx_corr_t015_kim1",
        "zone_lb_hs_max_kim0",
        "zone_lb_hs_max_kim1",
        "zone_lb_h_sum_kim0",
        "zone_lb_h_sum_kim1",
        "zone_rb_hs_max_kim0",
        "zone_rb_hs_max_kim1",
        "zone_rb_h_sum_kim0",
        "zone_rb_h_sum_kim1",
    ]
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in sorted(summary_rows, key=lambda r: (int(r["N"]), int(r["K"]))):
            writer.writerow([
                f"{row.get(col, ''):.5g}" if isinstance(row.get(col, ""), (float, int)) and not isinstance(row.get(col, ""), bool) and row.get(col, "") != "" else f"{row.get(col, '')}"
                for col in header
            ])

    print(f"[process_n_k_kim_npz] runs loaded: {len(runs)}")
    print(f"[process_n_k_kim_npz] summary csv: {summary_csv}")
    return {
        "runs_count": len(runs),
        "summary_csv": summary_csv,
        "output_dir": out_dir,
    }


if __name__ == "__main__":
    main()
