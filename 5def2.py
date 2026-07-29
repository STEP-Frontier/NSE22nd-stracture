"""質量分布CSVから慣性分布荷重、せん断力、曲げモーメントを求める。"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np


# ---- 入力条件 ---------------------------------------------------------------
CSV_PATH = Path(__file__).with_name("全体アセンブリ_燃焼終了時 v5_slice_mass_debug.csv")
OUTPUT_CSV = Path(__file__).with_name("5def2_bending_moment_distribution.csv")
OUTPUT_PNG = Path(__file__).with_name("5def2_bending_moment_distribution.png")
COMPARISON_PNG = Path(__file__).with_name("5def2_point_load_moment_comparison.png")

# 機体軸x [m]。Fusion CSVのZ軸を機体軸xとして扱う。
XN = 1.595-0.166  # N_N の作用位置
XF = 1.595-1.354  # N_F の作用位置
# 1.595はFusion上でのノーズ先端位置．

# 5def1.py と同じ空力荷重条件。
S = math.pi * 0.06**2
RHO_AIR = 1.23
VX = 49.897
VY = 9.000
CNN = 2.00
CNF = 8.33

# Fusion 360から取得した重心まわりのピッチ慣性モーメントを入力する欄。
# 単位は Fusion出力と同じ g mm^2。None の場合はCSV質量分布から算出する。
# 例: FUSION_INERTIA_G_MM2 = 1.170964e9
FUSION_INERTIA_G_MM2 = None

def normal_forces():
    """同一方向を正とする符号規約でN_N, N_Fを返す。

    w_xを正、空力点荷重N_N/N_Fを負とするため、空力式で得た大きさに
    負符号を付けて返す。
    """
    alpha_rad = math.atan2(VY, VX)
    nn_magnitude = RHO_AIR * (VX**2+VY**2) * CNN * alpha_rad * S / 2.0
    nf_magnitude = RHO_AIR * (VX**2+VY**2) * CNF * alpha_rad * S / 2.0
    return -nn_magnitude, -nf_magnitude


def read_linear_density(csv_path: Path):
    """linear_density_g_per_mmを区間一定のrho_x [kg/m] として読む。"""
    with csv_path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))

    required = {"z_lower", "z_upper", "linear_density_g_per_mm"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"CSV must contain: {', '.join(sorted(required))}")

    x_lower_m = np.array([float(row["z_lower"]) / 1000.0 for row in rows])
    x_upper_m = np.array([float(row["z_upper"]) / 1000.0 for row in rows])
    # g/mm = kg/m（1000 mm/m と 1 kg/1000 g が相殺される）。
    rho_x_kg_m = np.array([float(row["linear_density_g_per_mm"]) for row in rows])
    if np.any(x_upper_m <= x_lower_m) or np.any(rho_x_kg_m < 0.0):
        raise ValueError("CSV contains an invalid slice interval or negative linear density.")

    order = np.argsort(x_lower_m)
    return x_lower_m[order], x_upper_m[order], rho_x_kg_m[order]


def make_grid(x_lower_m, x_upper_m):
    """CSVスライス境界とN_N/N_Fの作用位置を含む数値積分格子を作る。"""
    if not (x_lower_m[0] <= XF < XN <= x_upper_m[-1]):
        raise ValueError("XF and XN must be inside the CSV range and satisfy XF < XN.")
    # x=0 は一点載荷試験の左側固定点でもある。CSVの先頭に質量がない
    # 区間を追加しても、実機荷重の数値積分結果には影響しない。
    return np.unique(np.concatenate(([0.0], x_lower_m, x_upper_m, [XF, XN])))


def sample_piecewise_constant(grid_m, x_lower_m, x_upper_m, values):
    """各積分区間中点のrho_xを取得する。"""
    midpoint_m = (grid_m[:-1] + grid_m[1:]) * 0.5
    index = np.searchsorted(x_upper_m, midpoint_m, side="right")
    sampled = np.zeros_like(midpoint_m)
    for i, source_index in enumerate(index):
        if source_index < len(values) and x_lower_m[source_index] <= midpoint_m[i]:
            sampled[i] = values[source_index]
    return sampled


def integrate_shear_and_moment(grid_m, w_x_n_m, nn_n, nf_n):
    """V(x)=int(w_x dx)+N_F H(x-X_F)+N_N H(x-X_N)を数値積分する。

    この形は、提示された区分式を全区間で矛盾なく記述したもの。
    - 0 <= x < X_F:       V = integral(w_x dx)
    - X_F <= x < X_N:     V = N_F + integral(w_x dx)
    - X_N <= x:           V = N_N + N_F + integral(w_x dx)
    曲げモーメントは M(x)=int(V dx) として、区間一定w_xを厳密に積分する。
    """
    dx_m = np.diff(grid_m)
    point_loads_n = np.zeros_like(grid_m)
    point_loads_n[np.isclose(grid_m, XF)] = nf_n
    point_loads_n[np.isclose(grid_m, XN)] = nn_n

    shear_n = np.zeros_like(grid_m)
    moment_nm = np.zeros_like(grid_m)
    shear_before_segment_n = 0.0
    for i, dx in enumerate(dx_m):
        # x_iの点荷重を先に加える。点荷重でMは不連続にならない。
        shear_before_segment_n += point_loads_n[i]
        shear_n[i] = shear_before_segment_n
        moment_nm[i + 1] = (
            moment_nm[i]
            + shear_before_segment_n * dx
            + 0.5 * w_x_n_m[i] * dx**2
        )
        shear_before_segment_n += w_x_n_m[i] * dx

    shear_before_segment_n += point_loads_n[-1]
    shear_n[-1] = shear_before_segment_n
    return shear_n, moment_nm


def point_load_test_moment(grid_m, actual_moment_nm, load_position_m):
    """x=0/XNの単純支持・一点載荷試験の必要荷重とM分布を返す。

    荷重位置はCSV質量分布から得た重心とし、各内点で
    M_test >= 2 * abs(M_actual) を満たす最小の一点荷重を選ぶ。
    XNより大きい範囲は要求どおり比較対象から除外する。
    """
    if not (0.0 < load_position_m < XN):
        raise ValueError("The point-load position must be between 0 and XN.")

    unit_moment_nm_per_n = np.zeros_like(grid_m)
    active = (grid_m >= 0.0) & (grid_m <= XN)
    left_of_load = active & (grid_m <= load_position_m)
    right_of_load = active & (grid_m > load_position_m)
    unit_moment_nm_per_n[left_of_load] = (
        grid_m[left_of_load] * (XN - load_position_m) / XN
    )
    unit_moment_nm_per_n[right_of_load] = (
        load_position_m * (XN - grid_m[right_of_load]) / XN
    )

    # 支点そのものを除く。支点の曲げモーメントは定義上ゼロである。
    valid = (grid_m > 1.0e-9) & (grid_m < XN - 1.0e-9)
    required_load_n = float(np.max(
        2.0 * np.abs(actual_moment_nm[valid]) / unit_moment_nm_per_n[valid]
    ))
    return required_load_n, required_load_n * unit_moment_nm_per_n


def write_result_csv(
    path,
    grid_m,
    rho_x_kg_m,
    inertial_acceleration_m_s2,
    w_x_n_m,
    shear_n,
    moment_nm,
    point_load_test_moment_nm,
):
    """積分に使ったw_xと、節点のV/Mを確認用CSVへ出力する。"""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "x_m", "rho_x_kg_per_m", "inertial_acceleration_m_per_s2",
            "w_x_n_per_m", "shear_n", "bending_moment_nm",
            "abs_bending_moment_nm", "point_load_test_moment_nm",
        ])
        for i, x_m in enumerate(grid_m):
            rho_value = rho_x_kg_m[i] if i < len(rho_x_kg_m) else 0.0
            acceleration_value = (
                inertial_acceleration_m_s2[i]
                if i < len(inertial_acceleration_m_s2)
                else 0.0
            )
            w_value = w_x_n_m[i] if i < len(w_x_n_m) else 0.0
            writer.writerow([
                x_m, rho_value, acceleration_value, w_value, shear_n[i], moment_nm[i],
                abs(moment_nm[i]), point_load_test_moment_nm[i],
            ])


def plot_result(grid_m, w_x_n_m, shear_n, moment_nm):
    """w_x、せん断力、曲げモーメントを保存・表示する。"""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams["font.family"] = "Meiryo"
    mpl.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    x_mid_m = (grid_m[:-1] + grid_m[1:]) * 0.5

    axes[0].step(x_mid_m, w_x_n_m, where="mid", color="tab:blue")
    axes[0].set_ylabel("w_x [N/m]")
    axes[0].grid(True)

    axes[1].plot(grid_m, shear_n, color="tab:orange")
    axes[1].set_ylabel("V [N]")
    axes[1].grid(True)

    axes[2].plot(grid_m, moment_nm, color="tab:green")
    axes[2].set_xlabel("機軸座標 x [m] (Fusion Z)")
    axes[2].set_ylabel("M [N m]")
    axes[2].grid(True)
    fig.savefig(OUTPUT_PNG, dpi=180)
    plt.show()


def plot_point_load_comparison(grid_m, moment_nm, test_moment_nm, point_load_n, load_position_m):
    """実曲げモーメント絶対値と一点載荷試験の曲げモーメントを比較する。"""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams["font.family"] = "Meiryo"
    mpl.rcParams["axes.unicode_minus"] = False
    fig, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
    axis.plot(
        grid_m, test_moment_nm,
        label="test moment", color="tab:red", linewidth=2,
    )
    axis.plot(
        grid_m, np.abs(moment_nm),
        label="base moment", color="tab:green", linewidth=2,
    )
    axis.set_xlabel("x [m]")
    axis.set_ylabel("M[Nm]")
    axis.grid(True)
    axis.legend(loc="best")
    fig.savefig(COMPARISON_PNG, dpi=180)
    plt.show()


def main():
    x_lower_m, x_upper_m, rho_from_csv_kg_m = read_linear_density(CSV_PATH)
    grid_m = make_grid(x_lower_m, x_upper_m)
    rho_x_kg_m = sample_piecewise_constant(grid_m, x_lower_m, x_upper_m, rho_from_csv_kg_m)
    dx_m = np.diff(grid_m)
    x_segment_m = (grid_m[:-1] + grid_m[1:]) * 0.5
    segment_mass_kg = rho_x_kg_m * dx_m
    mass_kg = float(np.sum(segment_mass_kg))
    xg_m = float(np.sum(segment_mass_kg * x_segment_m) / mass_kg)

    nn_n, nf_n = normal_forces()
    # 機体重心まわりのピッチ慣性モーメントと、ノーズ／フィン荷重が
    # 作るモーメントから角加速度を求める。
    inertia_from_csv_kg_m2 = float(np.sum(segment_mass_kg * (x_segment_m - xg_m)**2))
    if FUSION_INERTIA_G_MM2 is None:
        inertia_kg_m2 = inertia_from_csv_kg_m2
        inertia_source = "CSV mass distribution"
    else:
        # 1 g mm^2 = 10^-3 kg * (10^-3 m)^2 = 10^-9 kg m^2.
        inertia_kg_m2 = float(FUSION_INERTIA_G_MM2) * 1.0e-9
        inertia_source = "Fusion input"
    external_moment_nm = nn_n * (XN - xg_m) + nf_n * (XF - xg_m)
    if inertia_kg_m2 <= 0.0:
        raise ValueError("Mass moment of inertia about the CG must be positive.")
    qdot_rad_s2 = external_moment_nm / inertia_kg_m2

    # 物理的な角加速度は qdot = M_ext / I_G。
    # w_xは外力に釣り合う慣性力なので、慣性加速度は
    # a_inertia(x) = lambda - qdot * (x - x_G) とする。
    # N_N + N_F = - integral(w_x dx) を満たすlambdaを解く。
    angular_mass_moment_kg_m = float(np.sum(segment_mass_kg * (x_segment_m - xg_m)))
    lambda_m_s2 = (
        -(nn_n + nf_n) + qdot_rad_s2 * angular_mass_moment_kg_m
    ) / mass_kg
    inertial_acceleration_m_s2 = lambda_m_s2 - qdot_rad_s2 * (x_segment_m - xg_m)
    if np.any(inertial_acceleration_m_s2 < 0.0):
        print(
            "Warning: derived qdot makes w_x negative in part of the body; "
            "the signed distribution is retained for the physical integration."
        )
    w_x_n_m = rho_x_kg_m * inertial_acceleration_m_s2
    shear_n, moment_nm = integrate_shear_and_moment(grid_m, w_x_n_m, nn_n, nf_n)
    test_load_n, test_moment_nm = point_load_test_moment(grid_m, moment_nm, xg_m)
    write_result_csv(
        OUTPUT_CSV,
        grid_m,
        rho_x_kg_m,
        inertial_acceleration_m_s2,
        w_x_n_m,
        shear_n,
        moment_nm,
        test_moment_nm,
    )

    try:
        plot_result(grid_m, w_x_n_m, shear_n, moment_nm)
        plot_point_load_comparison(grid_m, moment_nm, test_moment_nm, test_load_n, xg_m)
    except ModuleNotFoundError:
        print("matplotlib is unavailable; skipped PNG plot generation.")

    resultant_w_n = float(np.sum(w_x_n_m * np.diff(grid_m)))
    peak_index = int(np.argmax(np.abs(moment_nm)))
    test_peak_index = int(np.argmax(test_moment_nm))
    print(f"CSV mass: {mass_kg:.6f} kg")
    print(f"Mass CG x_G: {xg_m:.6f} m")
    print(f"Mass moment of inertia I_G: {inertia_kg_m2:.6f} kg m^2 ({inertia_source})")
    print(f"Mass moment of inertia I_G: {inertia_kg_m2 * 1.0e9:.6f} g mm^2")
    print(f"N_N: {nn_n:.6f} N, N_F: {nf_n:.6f} N")
    print(f"External moment about CG: {external_moment_nm:.6f} N m")
    print(f"qdot: {qdot_rad_s2:.6f} rad/s^2")
    print(f"lambda: {lambda_m_s2:.6f} m/s^2")
    print(f"Integral w_x dx: {resultant_w_n:.6f} N")
    print(f"Force balance N_N + N_F + integral(w_x dx): {nn_n + nf_n + resultant_w_n:.6e} N")
    print(f"End shear V(L): {shear_n[-1]:.6e} N")
    print(f"End bending moment M(L): {moment_nm[-1]:.6e} N m")
    print(f"Point-load test supports: x=0.000000 m, x=XN={XN:.6f} m")
    print(f"Point-load position x_G: {xg_m:.6f} m")
    print(f"Required point-test load (>= 2*|M_actual|): {test_load_n:.6f} N")
    print(
        f"Point-load test peak bending moment: {test_moment_nm[test_peak_index]:.6f} N m "
        f"at x={grid_m[test_peak_index]:.6f} m"
    )
    print(
        f"Peak bending moment: {moment_nm[peak_index]:.6f} N m "
        f"at x={grid_m[peak_index]:.6f} m"
    )
    print(f"Result CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
