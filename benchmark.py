import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from maze_gen import generate_maze, plot_maze
from bfs_solver import bfs
from dfs_solver import dfs
from astar_solver import astar


# ── 3 loại mê cung để so sánh ─────────────────────────────────────────────
#   perfect    : 1 đường duy nhất (recursive backtracker thuần)
#   sparse     : thêm ít lối rẽ (extra_paths = 20)
#   dense      : thêm nhiều lối rẽ (extra_paths = 80)
# ──────────────────────────────────────────────────────────────────────────

MAZE_TYPES = {
    'Perfect\n(1 đường)':  {'extra_paths': 0},
    'Sparse\n(ít lối rẽ)': {'extra_paths': 20},
    'Dense\n(nhiều lối rẽ)': {'extra_paths': 80},
}
ROWS, COLS = 21, 21
SEED       = 42
N_RUNS     = 5   # chạy N lần lấy trung bình để kết quả ổn định hơn


def run_algo(algo_fn, maze, start, end, n=N_RUNS):
    """Chạy thuật toán n lần, trả về path/visited + thời gian trung bình."""
    path, visited = algo_fn(maze, start, end)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        algo_fn(maze, start, end)
        times.append(time.perf_counter() - t0)
    return path, visited, np.mean(times) * 1000  # ms


# ── 1. Vẽ 3 loại mê cung để thấy sự khác nhau ────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, (label, cfg) in zip(axes, MAZE_TYPES.items()):
    m, s, e = generate_maze(ROWS, COLS, seed=SEED, extra_paths=cfg['extra_paths'])
    plot_maze(m, start=s, end=e, title=label.replace('\n', ' '), ax=ax)
plt.suptitle('3 loại mê cung sử dụng trong benchmark', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()


# ── 2. Chạy benchmark ─────────────────────────────────────────────────────
print(f"\n{'='*72}")
print(f"{'Loại maze':<22} {'Algo':<6} {'Path':>6} {'Visited':>9} {'Time(ms)':>10}")
print(f"{'='*72}")

results = {}  # kết quả lưu để vẽ biểu đồ

for label, cfg in MAZE_TYPES.items():
    maze, start, end = generate_maze(ROWS, COLS, seed=SEED, **cfg)
    short_label = label.replace('\n', ' ')
    results[short_label] = {}

    for algo_name, algo_fn in [('BFS', bfs), ('DFS', dfs), ('A*', astar)]:
        path, visited, avg_ms = run_algo(algo_fn, maze, start, end)
        results[short_label][algo_name] = {
            'path': len(path), 'visited': len(visited), 'time': avg_ms
        }
        print(f"{short_label:<22} {algo_name:<6} {len(path):>6} {len(visited):>9} {avg_ms:>10.3f}")

    print(f"{'-'*72}")

print()


# ── 3. Vẽ kết quả từng thuật toán trên 3 loại maze ───────────────────────
maze_labels = [l.replace('\n', ' ') for l in MAZE_TYPES.keys()]
algos       = ['BFS', 'DFS', 'A*']
colors      = ['#3498DB', '#2ECC71', '#F39C12']
x           = np.arange(len(maze_labels))
width       = 0.25

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
metrics = [('path', 'Độ dài đường đi (bước)'), ('visited', 'Số ô đã duyệt'), ('time', 'Thời gian (ms)')]

for ax, (metric, ylabel) in zip(axes, metrics):
    for i, (algo, color) in enumerate(zip(algos, colors)):
        vals = [results[ml][algo][metric] for ml in maze_labels]
        bars = ax.bar(x + i*width, vals, width, label=algo, color=color,
                      edgecolor='black', linewidth=0.7)
        for bar, val in zip(bars, vals):
            fmt = f'{val:.2f}' if metric == 'time' else str(val)
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    fmt, ha='center', fontsize=8, fontweight='bold')

    ax.set_title(ylabel, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(maze_labels, fontsize=9)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

plt.suptitle('Benchmark: BFS vs DFS vs A* trên 3 loại mê cung', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()


# ── 4. Heatmap: visited cells — thấy rõ thuật toán nào duyệt vùng nào ────
fig, axes = plt.subplots(3, 3, figsize=(16, 16))

for row_i, (label, cfg) in enumerate(MAZE_TYPES.items()):
    maze, start, end = generate_maze(ROWS, COLS, seed=SEED, **cfg)
    short = label.replace('\n', ' ')

    for col_i, (algo_name, algo_fn) in enumerate([('BFS', bfs), ('DFS', dfs), ('A*', astar)]):
        path, visited, _ = run_algo(algo_fn, maze, start, end, n=1)
        ax = axes[row_i][col_i]
        plot_maze(maze, path=path, visited=visited, start=start, end=end,
                  title=f'{short}\n{algo_name} | path:{len(path)} vis:{len(visited)}',
                  ax=ax)

plt.suptitle('So sánh vùng duyệt: BFS / DFS / A* × 3 loại maze', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()


# ── 5. Scalability theo kích thước với 3 loại maze ────────────────────────
sizes      = [11, 21, 31, 41, 51]
scale_data = {label.replace('\n',' '): {'BFS':[], 'DFS':[], 'A*':[]} for label in MAZE_TYPES}

print("Scalability test...")
for sz in sizes:
    for label, cfg in MAZE_TYPES.items():
        short = label.replace('\n', ' ')
        m, s, e = generate_maze(sz, sz, seed=SEED, extra_paths=cfg['extra_paths'])
        for algo_name, algo_fn in [('BFS', bfs), ('DFS', dfs), ('A*', astar)]:
            _, _, avg_ms = run_algo(algo_fn, m, s, e, n=3)
            scale_data[short][algo_name].append(avg_ms)
    print(f"  {sz}x{sz} done")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
line_styles = {'BFS': ('o-', '#3498DB'), 'DFS': ('s--', '#2ECC71'), 'A*': ('^:', '#F39C12')}
maze_colors = {'Perfect (1 đường)': 1.0, 'Sparse (ít lối rẽ)': 0.6, 'Dense (nhiều lối rẽ)': 0.3}

for ax, (ml, algo_dict) in zip(axes, scale_data.items()):
    for algo, (ls, c) in line_styles.items():
        ax.plot(sizes, algo_dict[algo], ls, color=c, label=algo, lw=2, ms=8)
    ax.set_title(f'Scalability — {ml}', fontweight='bold')
    ax.set_xlabel('Kích thước (NxN)')
    ax.set_ylabel('Time (ms)')
    ax.legend(); ax.grid(alpha=0.3)

plt.suptitle('Thời gian chạy theo kích thước maze', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
print("Done!")


# ── 6. Phân tích hiệu quả: path/visited ratio ────────────────────────────
# ratio = path / visited: càng cao càng "lãng phí" ít
# (duyệt nhiều ô nhưng chỉ dùng được ít)
print("\n" + "="*72)
print("PHÂN TÍCH HIỆU QUẢ")
print("="*72)
print(f"{'Loại maze':<22} {'Algo':<6} {'Ratio path/vis':>15} {'Đánh giá':>12}")
print("-"*72)

for ml in maze_labels:
    for algo in algos:
        r   = results[ml][algo]
        ratio = r['path'] / r['visited'] if r['visited'] > 0 else 0
        if ratio >= 0.6:   grade = 'Tốt'
        elif ratio >= 0.4: grade = 'Trung bình'
        else:              grade = 'Kém'
        print(f"{ml:<22} {algo:<6} {ratio:>15.3f} {grade:>12}")
    print("-"*72)


# ── 7. Radar chart so sánh đa chiều ──────────────────────────────────────
# chuẩn hóa 4 tiêu chí về [0,1]: path ngắn, visited ít, thời gian nhanh, ratio cao
# điểm cao = tốt hơn

categories = ['Path ngắn', 'Visited ít', 'Tốc độ', 'Hiệu quả\n(ratio)']
N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]  # đóng vòng

fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw=dict(polar=True))

for ax, ml in zip(axes, maze_labels):
    for algo, color in zip(algos, ['#3498DB', '#2ECC71', '#F39C12']):
        r = results[ml][algo]
        ratio = r['path'] / r['visited']

        # lấy max của tất cả algo trong maze này để chuẩn hóa
        max_path    = max(results[ml][a]['path']    for a in algos)
        max_visited = max(results[ml][a]['visited'] for a in algos)
        max_time    = max(results[ml][a]['time']    for a in algos)
        max_ratio   = max(results[ml][a]['path']/results[ml][a]['visited'] for a in algos)

        # đảo ngược path/visited/time: nhỏ hơn = điểm cao hơn
        scores = [
            1 - r['path']    / max_path,     # path ngắn
            1 - r['visited'] / max_visited,  # visited ít
            1 - r['time']    / max_time,     # tốc độ nhanh
            ratio            / max_ratio,    # ratio cao
        ]
        scores += scores[:1]

        ax.plot(angles, scores, 'o-', linewidth=2, label=algo, color=color)
        ax.fill(angles, scores, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title(ml, fontsize=11, fontweight='bold', pad=15)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax.grid(True, alpha=0.3)

plt.suptitle('Radar Chart: So sánh đa tiêu chí BFS / DFS / A*',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()


# ── 8. Nhận xét tự động từ số liệu ───────────────────────────────────────
print("\n" + "="*72)
print("NHẬN XÉT TỰ ĐỘNG")
print("="*72)

for ml in maze_labels:
    print(f"\n[ {ml} ]")
    r = results[ml]

    # thuật toán nào nhanh nhất
    fastest = min(algos, key=lambda a: r[a]['time'])
    print(f"  - Nhanh nhất:        {fastest} ({r[fastest]['time']:.3f}ms)")

    # thuật toán nào tìm đường ngắn nhất
    shortest_path = min(r[a]['path'] for a in algos)
    shortest_algos = [a for a in algos if r[a]['path'] == shortest_path]
    print(f"  - Đường ngắn nhất:   {', '.join(shortest_algos)} ({shortest_path} bước)")

    # thuật toán nào duyệt ít nhất
    least_visited = min(algos, key=lambda a: r[a]['visited'])
    print(f"  - Duyệt ít nhất:     {least_visited} ({r[least_visited]['visited']} ô)")

    # DFS có tối ưu không
    dfs_path = r['DFS']['path']
    opt_path = min(r[a]['path'] for a in algos)
    if dfs_path > opt_path:
        print(f"  - DFS không tối ưu: dài hơn {dfs_path - opt_path} bước so với BFS/A*")
    else:
        print(f"  - DFS tình cờ tối ưu trên maze này (perfect maze chỉ có 1 đường)")

    # A* có hơn BFS không
    if r['A*']['visited'] < r['BFS']['visited']:
        saved = r['BFS']['visited'] - r['A*']['visited']
        print(f"  - A* tiết kiệm {saved} ô duyệt so với BFS nhờ heuristic")
    else:
        diff = r['A*']['visited'] - r['BFS']['visited']
        print(f"  - A* duyệt nhiều hơn BFS {diff} ô (heuristic kém hiệu quả trên maze này)")

print("\n" + "="*72)
print("KẾT LUẬN TỔNG QUÁT")
print("="*72)
print("""
  BFS   : Luôn tìm đường ngắn nhất. Duyệt nhiều ô nhưng code đơn giản.
           Phù hợp khi cần đảm bảo tối ưu và maze không quá lớn.

  DFS   : Nhanh nhất về thời gian thực thi. Nhưng không tối ưu khi maze
           có nhiều lối rẽ — đường tìm được có thể dài gấp 2-3 lần BFS/A*.

  A*    : Tìm đường ngắn nhất như BFS nhưng duyệt ít ô hơn nhờ heuristic.
           Overhead của heapq làm A* chậm hơn BFS trên maze nhỏ.
           Lợi thế thực sự thể hiện rõ khi maze lớn (>51x51).

  Dense maze: heuristic Manhattan gần như mất tác dụng khi maze có quá
           nhiều lối rẽ — A* và BFS duyệt số ô tương đương nhau.
""")
