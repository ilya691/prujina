import os
import io
import sys
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Потокобезопасный рендеринг графиков
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# 1. ДАННЫЕ ИЗ ЛЕКЦИИ №12 (Слайд 5: 19 замеров деформации x и силы F)
LECTURE_SPRING_X = np.array([
    0.0865, 0.1015, 0.1106, 0.1279, 0.1892,
    0.2695, 0.2888, 0.2425, 0.3465, 0.3225,
    0.3764, 0.4263, 0.4562, 0.4602, 0.4689,
    0.4630, 0.4829, 0.4850, 0.4823
])
LECTURE_SPRING_F = np.array([
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80,
    0.85, 0.90, 0.95, 1.00
])

# 2. НАТУРНЫЕ ДАННЫЕ С ФОРУМА (Пистолет Steel, 20 выстрелов, масса пули m = 0.70 г)
REAL_STEEL_DATA = {
    "Штатная пружина Steel (3.2 кгс)": {
        "force_kgf": 3.2,
        "V": np.array([451.9, 373.6, 442.8, 416.3, 464.2, 458.7, 469.2, 434.0, 413.9, 444.1]),
        "E": np.array([71.47, 48.85, 68.63, 60.66, 75.42, 73.64, 77.05, 65.92, 59.96, 69.03]),
    },
    "Усиленная пружина Walther (4.2 кгс)": {
        "force_kgf": 4.2,
        "V": np.array([390.3, 413.1, 384.0, 390.5, 394.0, 408.1, 402.9, 414.0, 432.7, 426.4]),
        "E": np.array([53.32, 59.73, 51.61, 53.37, 54.83, 58.29, 56.81, 59.99, 65.53, 63.64]),
    }
}

# 3. СПРАВОЧНИК ПРУЖИН АВТОМАТИЧЕСКОГО ОРУЖИЯ
AUTO_WEAPON_SPRINGS = {
    "Возвратная пружина (АК-74)": {"k_true": 480.0, "max_x": 0.14, "noise": 1.8},
    "Буферная пружина (AR-15)": {"k_true": 620.0, "max_x": 0.095, "noise": 2.1},
    "Пружина магазина (30 патр.)": {"k_true": 210.0, "max_x": 0.18, "noise": 1.2},
    "Пружина автоспуска": {"k_true": 85.0, "max_x": 0.015, "noise": 0.4},
}

def calculate_mse(y_obs: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_obs - y_pred) ** 2))

def calculate_r2(y_obs: np.ndarray, y_pred: np.ndarray) -> float:
    mse = calculate_mse(y_obs, y_pred)
    var = float(np.var(y_obs))
    return 1.0 - (mse / var) if var != 0 else 0.0

def render_fig_to_rgb(fig) -> Image.Image:
    """Рендеринг фигуры строго фиксированного размера в RGB без прыгающей обрезки полей."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor='white', bbox_inches=None)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")

def save_smooth_gif(rgb_frames: list, out_path: str, duration: int = 100):
    """Сохранение плавного GIF без белого мигания с единой палитрой и disposal=2."""
    palette_base = rgb_frames[0].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    p_frames = [
        frame.quantize(palette=palette_base, dither=Image.Dither.NONE)
        for frame in rgb_frames
    ]
    p_frames[0].save(
        out_path,
        save_all=True,
        append_images=p_frames[1:],
        duration=duration,
        loop=0,
        disposal=2,
        optimize=False
    )

def draw_helical_spring(ax, x_start: float, x_end: float, y_center: float,
                        radius: float = 0.012, coils: int = 14, color: str = 'black', lw: float = 2.0):
    length = x_end - x_start
    lead = length * 0.06
    t = np.linspace(0, 2 * np.pi * coils, 260)
    x_body = x_start + lead + (length - 2 * lead) * (t / (2 * np.pi * coils))
    y_body = y_center + radius * np.sin(t)
    xs = np.concatenate([[x_start, x_start + lead], x_body, [x_end - lead, x_end]])
    ys = np.concatenate([[y_center, y_center], y_body, [y_center, y_center]])
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle='round')
def worker_real_steel(task_id: int, preload_m: float, filter_outliers: bool, out_dir: str) -> str:
    g = 9.80665
    k_list, v_list = [], []
    for name, d in REAL_STEEL_DATA.items():
        k_val = (d["force_kgf"] * g) / preload_m
        V_arr = d["V"][d["V"] > 380.0] if (filter_outliers and "Штатная" in name) else d["V"]
        for v in V_arr:
            k_list.append(k_val)
            v_list.append(v)

    k_arr, v_arr = np.array(k_list), np.array(v_list)
    coeffs = np.polyfit(k_arr, v_arr, deg=1)
    v_pred = np.polyval(coeffs, k_arr)
    mse, r2 = calculate_mse(v_arr, v_pred), calculate_r2(v_arr, v_pred)

    loo_sq, frames = [], []
    k_grid = np.linspace(min(k_arr) * 0.92, max(k_arr) * 1.08, 50)
    for i in range(len(k_arr)):
        k_tr, v_tr = np.delete(k_arr, i), np.delete(v_arr, i)
        c_cv = np.polyfit(k_tr, v_tr, deg=1)
        loo_sq.append((v_arr[i] - np.polyval(c_cv, k_arr[i])) ** 2)

        fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=90)
        ax.scatter(k_tr, v_tr, color='steelblue', label='Обучающие замеры')
        ax.scatter([k_arr[i]], [v_arr[i]], color='crimson', s=85, zorder=5, label=f'Тест LOOCV #{i+1}')
        ax.plot(k_grid, np.polyval(c_cv, k_grid), color='darkorange', lw=2, label=f'V = {c_cv[0]:.4f}·k + {c_cv[1]:.1f}')
        ax.set_title(f"Steel LOOCV (x0 = {preload_m*1000:.1f} мм) | Шаг {i+1}/{len(k_arr)}")
        ax.set_xlabel("Жёсткость k (Н/м)")
        ax.set_ylabel("Скорость V (м/с)")
        ax.set_ylim(355, 490)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend(loc='upper right', fontsize=8)
        fig.tight_layout()
        frames.append(render_fig_to_rgb(fig))

    gif_path = os.path.join(out_dir, f"loocv_steel_{task_id}_x0_{int(preload_m*1000)}mm.gif")
    save_smooth_gif(frames, gif_path, duration=180)
    k_std, k_stiff = (3.2 * g) / preload_m, (4.2 * g) / preload_m
    return (
        f"[МНК + LOOCV] Steel (x0 = {preload_m*1000:.1f} мм): k_шт = {k_std:.1f} Н/м, k_ус = {k_stiff:.1f} Н/м | "
        f"R2 = {r2:.4f} | MSE = {mse:.2f} | LOOCV RMSE = {np.sqrt(np.mean(loo_sq)):.2f} м/с\n"
        f"  -> GIF: {gif_path}"
    )

def worker_physics_bolt_recoil(task_id: int, preload_m: float, out_dir: str) -> str:
    g = 9.80665
    k_std = (3.2 * g) / preload_m
    k_stiff = (4.2 * g) / preload_m
    max_stroke_m, m_bolt, p_imp, dt = 0.045, 0.280, 1.65, 0.00025
    t_steps = np.arange(0, 0.0155, dt)

    def sim(k_val):
        x, v = 0.0, p_imp / m_bolt
        xs, fs, es = [], [], []
        for _ in t_steps:
            f = k_val * (preload_m + x)
            xs.append(x)
            fs.append(f)
            es.append(0.5 * k_val * ((preload_m + x) ** 2))
            if x < max_stroke_m and v > 0:
                v = max(0.0, v - (f / m_bolt) * dt)
                x = min(max_stroke_m, x + v * dt)
            else:
                v = 0.0
        return np.array(xs), np.array(fs), np.array(es)

    x1, f1, e1 = sim(k_std)
    x2, f2, e2 = sim(k_stiff)
    frames, L_free = [], 0.115
    for idx in np.linspace(0, len(t_steps) - 1, 36, dtype=int):
        fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6), dpi=90)
        fig.suptitle(f"Физика отката затвора (x0={preload_m*1000:.0f} мм) | t = {t_steps[idx]*1000:.2f} мс", fontsize=10.5, fontweight='bold')
        for col, (x_arr, f_arr, k_v, clr, ttl) in enumerate([
            (x1, f1, k_std, '#1f77b4', 'Штатная (3.2 кгс)'),
            (x2, f2, k_stiff, '#d95f02', 'Усиленная (4.2 кгс)')
        ]):
            ax = axes[0, col]
            cur_len = max(0.025, L_free - (preload_m + x_arr[idx]))
            ax.axvline(0, color='black', lw=4)
            draw_helical_spring(ax, 0.0, cur_len, 0.05, radius=0.014, coils=14, color=clr, lw=2.2)
            ax.add_patch(patches.Rectangle((cur_len, 0.025), 0.024, 0.05, facecolor='#4a4a4a', edgecolor='black'))
            ax.text(cur_len + 0.012, 0.05, "Затвор", color='white', fontsize=7, ha='center', va='center', fontweight='bold')
            ax.annotate("", xy=(cur_len + 0.028, 0.088), xytext=(cur_len, 0.088), arrowprops=dict(arrowstyle="->", color='crimson', lw=2))
            ax.text(cur_len, 0.094, f"F={f_arr[idx]:.1f} Н", color='crimson', fontsize=8, fontweight='bold')
            ax.set_title(f"{ttl}: k={k_v:.0f} Н/м | x={x_arr[idx]*1000:.1f} мм", fontsize=8.5)
            ax.set_xlim(-0.005, 0.14)
            ax.set_ylim(0, 0.115)
            ax.set_yticks([])

        ax = axes[1, 0]
        xg = np.linspace(0, max_stroke_m * 1000, 40)
        ax.plot(xg, k_std * (preload_m + xg / 1000), color='#1f77b4', lw=1.5, label='Штатная')
        ax.plot(xg, k_stiff * (preload_m + xg / 1000), color='#d95f02', ls='--', lw=1.5, label='Усиленная')
        ax.scatter([x1[idx]*1000, x2[idx]*1000], [f1[idx], f2[idx]], color=['#1f77b4', '#d95f02'], s=50, zorder=5)
        ax.set_title("Сила упругости F(x) = k·(x0 + x)", fontsize=8.5)
        ax.set_xlabel("Ход x, мм", fontsize=8)
        ax.set_ylabel("Сила F, Н", fontsize=8)
        ax.grid(True, ls=':', alpha=0.7)
        ax.legend(fontsize=7.5)

        ax = axes[1, 1]
        ax.plot(t_steps[:idx+1]*1000, e1[:idx+1], color='#1f77b4', lw=1.6, label=f'E_шт={e1[idx]:.2f} Дж')
        ax.plot(t_steps[:idx+1]*1000, e2[:idx+1], color='#d95f02', ls='--', lw=1.6, label=f'E_ус={e2[idx]:.2f} Дж')
        ax.set_title("Энергия сжатия E = 0.5·k·(x0 + x)^2", fontsize=8.5)
        ax.set_xlabel("Время t, мс", fontsize=8)
        ax.set_ylabel("Энергия E, Дж", fontsize=8)
        ax.set_xlim(0, t_steps[-1]*1000)
        ax.set_ylim(0, max(e2)*1.15)
        ax.grid(True, ls=':', alpha=0.7)
        ax.legend(fontsize=7.5)

        fig.tight_layout()
        frames.append(render_fig_to_rgb(fig))

    gif_path = os.path.join(out_dir, f"physics_bolt_recoil_{task_id}_x0_{int(preload_m*1000)}mm.gif")
    save_smooth_gif(frames, gif_path, duration=90)
    return f"[ФИЗИКА ОТКАТА] Steel (x0={preload_m*1000:.0f} мм): k_шт={k_std:.0f} Н/м, k_ус={k_stiff:.0f} Н/м\n  -> GIF: {gif_path}"

def worker_physics_lecture_spring(out_dir: str) -> str:
    split_f = 0.70
    el_m = LECTURE_SPRING_F <= split_f
    k_el = np.polyfit(LECTURE_SPRING_X[el_m], LECTURE_SPRING_F[el_m], 1)[0]
    c_el = np.polyfit(LECTURE_SPRING_F[el_m], LECTURE_SPRING_X[el_m], 1)
    c_pl = np.polyfit(LECTURE_SPRING_F[~el_m], LECTURE_SPRING_X[~el_m], 1)

    frames, L0 = [], 0.25
    for i in range(len(LECTURE_SPRING_F)):
        cF, cx = LECTURE_SPRING_F[i], LECTURE_SPRING_X[i]
        is_el = cF <= split_f
        clr = '#2ca02c' if is_el else '#d62728'
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4), dpi=90)
        fig.suptitle(f"Физика нагружения (Лекция №12, шаг {i+1}/19) — {'УПРУГАЯ ЗОНА' if is_el else 'ЗОНА НАСЫЩЕНИЯ'}", fontsize=10, fontweight='bold')

        ax = axes[0]
        t_len = L0 + cx
        ax.plot([-0.15, 0.15], [0, 0], color='black', lw=4)
        t = np.linspace(0, 2 * np.pi * 12, 220)
        ax.plot(
            np.concatenate([[0, 0], 0.035 * np.sin(t), [0, 0]]),
            np.concatenate([[0, -0.03], -0.03 - (t_len - 0.06) * (t / (2 * np.pi * 12)), [-t_len + 0.03, -t_len]]),
            color=clr, lw=2.3
        )
        ax.add_patch(patches.Rectangle((-0.045, -t_len - 0.07), 0.09, 0.07, facecolor='#595959', edgecolor='black'))
        ax.text(0, -t_len - 0.035, f"m={(cF/9.81)*1000:.1f} г", color='white', fontsize=7.5, ha='center', va='center', fontweight='bold')
        ax.annotate("", xy=(0, -t_len - 0.15), xytext=(0, -t_len - 0.07), arrowprops=dict(arrowstyle="->", color='crimson', lw=2))
        ax.text(0.02, -t_len - 0.12, f"F={cF:.2f} Н\nx={cx:.3f} м", color='crimson', fontsize=8, fontweight='bold')
        ax.axhline(-L0, color='gray', ls='--', lw=1)
        ax.set_xlim(-0.16, 0.16)
        ax.set_ylim(-0.92, 0.05)
        ax.set_xticks([])
        ax.set_title(f"Закон Гука (упр.): k = {k_el:.4f} Н/м", fontsize=8.5)

        ax = axes[1]
        ax.scatter(LECTURE_SPRING_F[:i+1], LECTURE_SPRING_X[:i+1], color='black', s=30, label='Замеры')
        ax.scatter([cF], [cx], color=clr, s=80, zorder=5, label='Текущий шаг')
        ax.plot(np.linspace(0.10, split_f, 30), np.polyval(c_el, np.linspace(0.10, split_f, 30)), color='#2ca02c', lw=1.8, label='Гук (упр.)')
        ax.plot(np.linspace(split_f, 1.00, 30), np.polyval(c_pl, np.linspace(split_f, 1.00, 30)), color='#d62728', ls='--', lw=1.8, label='Насыщение')
        ax.set_xlim(0.05, 1.05)
        ax.set_ylim(0.05, 0.54)
        ax.set_xlabel("Сила F, Н", fontsize=8.5)
        ax.set_ylabel("Деформация x, м", fontsize=8.5)
        ax.grid(True, ls=':', alpha=0.7)
        ax.legend(loc='upper left', fontsize=7.5)

        fig.tight_layout()
        frames.append(render_fig_to_rgb(fig))

    gif_path = os.path.join(out_dir, "physics_lecture_spring_deformation.gif")
    save_smooth_gif(frames, gif_path, duration=200)
    return f"[ФИЗИКА ЛЕКЦИИ №12] Упругая зона k = {k_el:.4f} Н/м (19 шагов нагружения)\n  -> GIF: {gif_path}"
def worker_auto_spring(task_id: int, name: str, params: dict, n_points: int, out_dir: str) -> str:
    """Стендовый расчёт жёсткости k пружин автоматического оружия."""
    rng = np.random.default_rng(100 + task_id)
    x = np.linspace(0.002, params["max_x"], n_points)
    F = params["k_true"] * x + rng.normal(0, params["noise"], size=n_points)
    coeffs = np.polyfit(x, F, deg=1)
    r2 = calculate_r2(F, np.polyval(coeffs, x))
    mse = calculate_mse(F, np.polyval(coeffs, x))
    loo_sq = [(F[i] - np.polyval(np.polyfit(np.delete(x, i), np.delete(F, i), 1), x[i])) ** 2 for i in range(len(x))]
    return (
        f"[СТЕНД АВТО-ОРУЖИЯ] {name}: k_расч = {coeffs[0]:.2f} Н/м (ном. {params['k_true']:.1f}) | "
        f"R2 = {r2:.5f} | MSE = {mse:.3f} | LOOCV RMSE = {np.sqrt(np.mean(loo_sq)):.3f} Н"
    )

def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="Многопоточное моделирование оружейных пружин (CLI: МНК, валидация и физические GIF-симуляции)"
    )
    parser.add_argument("-t", "--threads", type=int, default=14, help="Количество потоков (по умолчанию: 14)")
    parser.add_argument("-p", "--preloads", type=int, default=3, help="Число вариаций преднатяга Steel от 15 до 30 мм (по умолчанию: 3)")
    parser.add_argument("-n", "--points", type=int, default=18, help="Число точек замера для пружин авто-оружия (по умолчанию: 18)")
    parser.add_argument("--no-filter", action="store_true", help="Не исключать выброс №2 в данных Steel (373.6 м/с)")
    parser.add_argument("--mode", choices=["all", "steel", "physics", "auto"], default="all",
                        help="Режим исследования: all (все), steel (только Steel), physics (физ. GIF), auto (авто-оружие)")
    parser.add_argument("-o", "--out-dir", type=str, default="output_cli_gifs", help="Папка для сохранения GIF")
    parser.add_argument("-i", "--interactive", action="store_true", help="Запустить интерактивное меню в терминале")
    return parser.parse_args()

def interactive_prompt():
    print("=" * 75)
    print("  МОДЕЛИРОВАНИЕ ОРУЖЕЙНЫХ ПРУЖИН (КОНСОЛЬНЫЙ РЕЖИМ)")
    print("=" * 75)
    try:
        t_in = input("Введите количество потоков [по умолчанию 14]: ").strip()
        threads = int(t_in) if t_in else 14

        p_in = input("Введите число вариаций преднатяга Steel (1..8) [по умолчанию 3]: ").strip()
        preloads_cnt = max(1, min(8, int(p_in))) if p_in else 3

        f_in = input("Исключать недонавеску №2 (373.6 м/с) в данных Steel? (y/n) [y]: ").strip().lower()
        filter_outliers = (f_in != 'n')

        print("\nВыберите режим расчёта:")
        print("  1 - Полный комплекс (МНК + LOOCV + Физика отката + Физика лекции + Авто-оружие)")
        print("  2 - Только физические GIF-симуляции (откат затвора и пружина из лекции)")
        print("  3 - Только регрессия и валидация данных Steel")
        print("  4 - Только стендовое моделирование пружин автоматического оружия")
        m_in = input("Ваш выбор (1-4): ").strip()
        mode_map = {"1": "all", "2": "physics", "3": "steel", "4": "auto"}
        mode = mode_map.get(m_in, "all")
    except ValueError:
        print("[ВНИМАНИЕ] Некорректный ввод, используются параметры по умолчанию (14 потоков, режим all).")
        threads, preloads_cnt, filter_outliers, mode = 14, 3, True, "all"

    return threads, preloads_cnt, 18, filter_outliers, mode, "output_cli_gifs"

def main():
    args = parse_cli_args()
    if args.interactive or len(sys.argv) == 1:
        threads, n_pr, n_pts, filter_out, mode, out_dir = interactive_prompt()
    else:
        threads = args.threads
        n_pr = args.preloads
        n_pts = args.points
        filter_out = not args.no_filter
        mode = args.mode
        out_dir = args.out_dir

    os.makedirs(out_dir, exist_ok=True)
    preloads = np.linspace(0.015, 0.030, n_pr) if n_pr > 1 else [0.020]

    tasks = []
    tid = 1
    if mode in ("all", "steel"):
        for p in preloads:
            tasks.append(("loocv_steel", tid, p, filter_out))
            tid += 1
    if mode in ("all", "physics"):
        for p in preloads:
            tasks.append(("phys_bolt", tid, p))
            tid += 1
        tasks.append(("phys_lec", tid))
        tid += 1
    if mode in ("all", "auto"):
        for name, prm in AUTO_WEAPON_SPRINGS.items():
            tasks.append(("auto", tid, name, prm))
            tid += 1

    print(f"\n[СТАРТ] Запуск {len(tasks)} задач в пуле на {threads} потоках...")
    print("-" * 75)

    with ThreadPoolExecutor(max_workers=threads) as executor:
        futures = []
        for t in tasks:
            if t[0] == "loocv_steel":
                futures.append(executor.submit(worker_real_steel, t[1], t[2], t[3], out_dir))
            elif t[0] == "phys_bolt":
                futures.append(executor.submit(worker_physics_bolt_recoil, t[1], t[2], out_dir))
            elif t[0] == "phys_lec":
                futures.append(executor.submit(worker_physics_lecture_spring, out_dir))
            elif t[0] == "auto":
                futures.append(executor.submit(worker_auto_spring, t[1], t[2], t[3], n_pts, out_dir))

        for future in as_completed(futures):
            try:
                print(future.result())
                print("-" * 75)
            except Exception as exc:
                print(f"[ОШИБКА ПОТОКА] {exc}")

    print(f"\n[ГОТОВО] Все расчёты завершены. GIF-анимации сохранены в: {os.path.abspath(out_dir)}")

if __name__ == "__main__":
    main()
