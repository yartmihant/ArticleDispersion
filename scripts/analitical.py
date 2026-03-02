import numpy as np

def ricker(t, f0, t0=None):
    """
        t0 = 1/f0 (если не задан)
        tau = pi*f0*(t - t0)
        p(t) = (1 - 2 tau^2) * exp(-tau^2)
    t может быть скаляром или np-массивом.
    """
    if t0 is None:
        t0 = 1.0 / max(1e-12, float(f0))
    tau = np.pi * float(f0) * (t - float(t0))
    return (1.0 - 2.0 * tau * tau) * np.exp(-(tau * tau))


def ricker_dt(t, f0, t0=None):
    """
    Производная по времени от ricker.
    dp/dt = dp/dtau * dtau/dt, dtau/dt = pi*f0
    где dp/dtau = (-6 tau + 4 tau^3) exp(-tau^2)
    """
    if t0 is None:
        t0 = 1.0 / max(1e-12, float(f0))
    a = np.pi * float(f0)
    tau = a * (t - float(t0))
    dp_dtau = (-6.0 * tau + 4.0 * tau**3) * np.exp(-(tau**2))
    return dp_dtau * a


def phi_dot_strict_scalar(r, t, cp, f0, rho, t0=None, C=1.0, n_u=1800, r_eps=1e-6, eps=1e-15):
    """
    Строгое φ̇(r,t) для 2D Green с УЧЁТОМ фронтового члена.
    Континуальная модель:
        φ̈ - c_p^2 Δφ = (C/ρ) p(t) δ(x)

    Для a=r/cp, t>a:
        φ̇(r,t) = (C/ρ) * 1/(2π cp) * [ p(t-a)/sqrt(t^2-a^2)  +  ∫_0^U p'(t - a cosh u) du ]
        U = arccosh(t/a)

    Если t<=a => 0.
    """
    r = float(r)
    if r < r_eps:
        r = r_eps
    a = r / float(cp)
    if t <= a:
        return 0.0

    # фронтовой член
    denom = float(np.sqrt(max(t*t - a*a, eps)))
    front = float(ricker(t - a, f0, t0=t0)) / denom

    # гладкий интеграл по u
    U = float(np.arccosh(t / a))
    u = np.linspace(0.0, U, int(n_u), dtype=float)
    s = a * np.cosh(u)
    integ = float(np.trapezoid(ricker_dt(t - s, f0, t0=t0), u))

    return (float(C) / float(rho)) * (1.0 / (2.0 * float(np.pi) * float(cp))) * (front + integ)


def strict_vx_snapshot(
    x,
    t,
    cp,
    f0,
    rho,
    *,
    x0=0.0,
    t0=None,
    C=1.0,
    dr=1.0,
    n_u=1800,
    r_eps=1e-6,
    eps=1e-15,
):
    """
    1) Функция вычисления строгого аналитического решения v_x(x,t) на оси X.

    Вход:
      x   : np-массив координат (м)
      t   : время (с)
      cp  : скорость P-волны (м/с)
      f0  : доминантная частота Рикера (Гц)
      rho : плотность (кг/м^3)
      np  : модуль numpy (передать снаружи)
    Параметры:
      x0  : положение источника по x
      t0  : сдвиг Рикера; если None, то t0=1/f0 как у вас
      C   : амплитудный множитель источника (обычно неизвестен; для сравнения можно подбирать)
      dr  : шаг для численной производной по r
      n_u : число узлов интегрирования по u
    Выход:
      vx : np-массив v_x(x,t)
    """
    x = np.asarray(x, dtype=float)
    r = np.abs(x - float(x0))

    rp = r + float(dr)
    rm = np.maximum(r - float(dr), float(r_eps))

    # φ̇(r±dr,t)
    phi_p = np.empty_like(rp, dtype=float)
    phi_m = np.empty_like(rm, dtype=float)

    for i in range(rp.size):
        phi_p[i] = phi_dot_strict_scalar(
            float(rp[i]), float(t), float(cp), float(f0), float(rho), 
            t0=t0, C=float(C), n_u=int(n_u), r_eps=float(r_eps), eps=float(eps)
        )
        phi_m[i] = phi_dot_strict_scalar(
            float(rm[i]), float(t), float(cp), float(f0), float(rho), 
            t0=t0, C=float(C), n_u=int(n_u), r_eps=float(r_eps), eps=float(eps)
        )

    # v_r = ∂_r φ̇
    v_r = (phi_p - phi_m) / (2.0 * float(dr))

    # на оси x: v_x = sign(x-x0) * v_r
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
    x_min=10.0,
    x_max=300.0,
    dr=1.0,
    n_u=1800,
    r_eps=1e-6,
    eps=1e-15,
    return_details=False,
):
    """
    2) Корреляция формы переданного решения с аналитическим (строгим).

    Алгоритм:
      - строим строгую аналитику с C=1: vx_an_shape(x)
      - берём маску прямого прихода (±window_cycles/f0 вокруг tau=0) и диапазон [x_min, x_max]
      - масштабируем аналитику по максимуму на маске:
            C_max = max|vx_num| / max|vx_an_shape|
      - считаем корреляцию формы на маске:
            corr = <(a-mean(a)),(b-mean(b))> / (||a-mean(a)|| ||b-mean(b)||)

    Возвращает:
      corr (float)
      + при return_details=True: (corr, C_max, mask_count)
    """
    vx_num = np.asarray(vx_num, dtype=float)
    x = np.asarray(x, dtype=float)

    if t0 is None:
        t0_eff = 1.0 / max(1e-12, float(f0))
    else:
        t0_eff = float(t0)

    r = np.abs(x - float(x0))
    tau = float(t) - r / float(cp) - t0_eff
    dt_win = float(window_cycles) / max(1e-30, float(f0))

    mask = (np.abs(tau) <= dt_win)
    if x_min is not None:
        mask &= (x >= float(x_min))
    if x_max is not None:
        mask &= (x <= float(x_max))

    if not np.any(mask):
        if return_details:
            return 0.0, 0.0, 0
        return 0.0

    vx_an_shape = strict_vx_snapshot(
        x, t, cp, f0, rho, x0=x0, t0=t0, C=1.0, dr=dr, n_u=n_u, r_eps=r_eps, eps=eps
    )

    num_max = float(np.max(np.abs(vx_num[mask])))
    an_max = float(np.max(np.abs(vx_an_shape[mask])))
    C_max = num_max / (an_max + float(eps))

    a = (C_max * vx_an_shape)[mask]
    b = vx_num[mask]

    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))

    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0)) + float(eps)
    corr = float(np.dot(a0, b0) / denom)

    if return_details:
        return corr, C_max, int(np.sum(mask))
    return corr



def run_npz_shape_correlation_test(
    npz_path,
    # параметры среды/сигнала
    cp,
    f0,
    rho,
    # параметры сравнения/среза
    t_target=0.15,
    x_key="x",
    times_key="times",
    values_key="values",
    # параметры источника/аналитики
    x0=0.0,
    t0=None,              # если None, используется t0=1/f0 как в build_ricker
    # параметры окна и вычисления
    window_cycles=4.0,
    x_min=0.0,
    x_max=360.0,
    dr=1.0,
    n_u=1800,
    r_eps=1e-6,
    eps=1e-15,
):
    """
    Возвращает:
      corr, details_dict

    details_dict содержит:
      - t_used, time_index
      - C_max (масштаб по максимуму на маске)
      - mask_count
      - corr
    """
    data = np.load(npz_path)
    x = data[x_key].astype(float)
    times = data[times_key].astype(float)
    values = data[values_key].astype(float)

    # ближайшее время к t_target
    it = int(np.argmin(np.abs(times - float(t_target))))
    t_used = float(times[it])
    vx_num = values[it].astype(float)

    # корреляция формы со строгой аналитикой
    corr, C_max, mask_count = shape_correlation_with_strict(
        vx_num,
        x,
        t_used,
        float(cp),
        float(f0),
        float(rho),
        x0=float(x0),
        t0=t0,
        window_cycles=float(window_cycles),
        x_min=x_min,
        x_max=x_max,
        dr=float(dr),
        n_u=int(n_u),
        r_eps=float(r_eps),
        eps=float(eps),
        return_details=True,
    )

    details = {
        "t_used": t_used,
        "time_index": it,
        "C_max": float(C_max),
        "mask_count": int(mask_count),
        "corr": float(corr),
        "npz_path": str(npz_path),
    }

    # печать
    print("NPZ:", details["npz_path"])
    print("t_target:", float(t_target), " -> t_used:", details["t_used"], " (index:", details["time_index"], ")")
    print("corr(shape) =", details["corr"])
    print("C_max =", details["C_max"], " mask_count =", details["mask_count"])

    return float(corr), details


run_npz_shape_correlation_test(
    r"W:\Base\Research\TrySEMGPU\sandbox\article_dispersion\plot_lamb_wave_highorder_mesh_3_4_1\stand_npz\05_seismo.npz", 
    cp=1800.0, f0=30.0, rho=2000.0,
    t_target=0.15,
    x_min=0.0, x_max=360.0,
    window_cycles=4.0,
    n_u=1800
)