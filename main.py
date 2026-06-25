import time
import random
import numpy as np
import matplotlib.pyplot as plt
from maze_gen import generate_maze, plot_maze
from bfs_solver import bfs
from dfs_solver import dfs
from astar_solver import astar
from qlearning_solver import q_learning, get_path_from_Q


# ── Cấu hình ──────────────────────────────────────────────────────────────
ROWS, COLS   = 21, 21
EXTRA_PATHS  = 40   # số tường phá thêm để tạo nhiều lối rẽ
SEED         = 42
QL_EPISODES  = 3000
# ──────────────────────────────────────────────────────────────────────────

maze, START, END = generate_maze(ROWS, COLS, seed=SEED, extra_paths=EXTRA_PATHS)


# ── 1. Chạy từng thuật toán ───────────────────────────────────────────────
t0 = time.time(); path_bfs,   vis_bfs   = bfs(maze, START, END);   time_bfs   = time.time() - t0
t0 = time.time(); path_dfs,   vis_dfs   = dfs(maze, START, END);   time_dfs   = time.time() - t0
t0 = time.time(); path_astar, vis_astar = astar(maze, START, END); time_astar = time.time() - t0

print('Training Q-Learning...')
t0 = time.time()
Q, rewards_log = q_learning(maze, START, END, episodes=QL_EPISODES)
time_ql_train  = time.time() - t0
print(f'Done! {time_ql_train:.2f}s')
t0 = time.time(); path_ql = get_path_from_Q(Q, maze, START, END); time_ql = time.time() - t0


# ── 2. Bảng so sánh ───────────────────────────────────────────────────────
print()
print('=' * 60)
print(f"{'Thuật toán':<14} {'Path (bước)':>12} {'Visited (ô)':>12} {'Time (ms)':>12}")
print('-' * 60)
print(f"{'BFS':<14} {len(path_bfs):>12} {len(vis_bfs):>12} {time_bfs*1000:>11.3f}")
print(f"{'DFS':<14} {len(path_dfs):>12} {len(vis_dfs):>12} {time_dfs*1000:>11.3f}")
print(f"{'A*':<14} {len(path_astar):>12} {len(vis_astar):>12} {time_astar*1000:>11.3f}")
print(f"{'Q-Learning':<14} {len(path_ql):>12} {'N/A':>12} {time_ql*1000:>11.3f}")
print('=' * 60)
print('* Q-Learning: thời gian inference sau khi train')


# ── 3. Vẽ 4 mê cung so sánh ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 14))
configs = [
    (path_bfs,   vis_bfs,   f'BFS | {len(path_bfs)} bước | {len(vis_bfs)} ô'),
    (path_dfs,   vis_dfs,   f'DFS | {len(path_dfs)} bước | {len(vis_dfs)} ô'),
    (path_astar, vis_astar, f'A*  | {len(path_astar)} bước | {len(vis_astar)} ô'),
    (path_ql,    None,      f'Q-Learning | {len(path_ql)} bước'),
]
for ax, (path, vis, title) in zip(axes.flatten(), configs):
    plot_maze(maze, path=path, visited=vis, start=START, end=END, title=title, ax=ax)

plt.suptitle('So sánh 4 thuật toán giải mê cung', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()


# ── 4. Biểu đồ so sánh định lượng ────────────────────────────────────────
algos  = ['BFS', 'DFS', 'A*', 'Q-Learning']
colors = ['#3498DB', '#2ECC71', '#F39C12', '#E74C3C']

path_lens = [len(path_bfs), len(path_dfs), len(path_astar), len(path_ql)]
vis_counts = [len(vis_bfs), len(vis_dfs), len(vis_astar), 0]
times_ms   = [time_bfs*1000, time_dfs*1000, time_astar*1000, time_ql*1000]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# độ dài path
bars = axes[0].bar(algos, path_lens, color=colors, edgecolor='black', linewidth=0.8)
axes[0].set_title('Độ dài đường đi (bước)', fontweight='bold')
axes[0].set_ylabel('Số bước')
for bar, val in zip(bars, path_lens):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 str(val), ha='center', fontweight='bold')

# số ô đã duyệt (BFS/DFS/A* thôi, Q-Learning không tính)
bars2 = axes[1].bar(algos[:3], vis_counts[:3], color=colors[:3], edgecolor='black', linewidth=0.8)
axes[1].set_title('Số ô đã duyệt', fontweight='bold')
axes[1].set_ylabel('Số ô')
for bar, val in zip(bars2, vis_counts[:3]):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 str(val), ha='center', fontweight='bold')

# thời gian chạy
bars3 = axes[2].bar(algos, times_ms, color=colors, edgecolor='black', linewidth=0.8)
axes[2].set_title('Thời gian chạy (ms)\n[Q-Learning: inference]', fontweight='bold')
axes[2].set_ylabel('ms')
for bar, val in zip(bars3, times_ms):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001,
                 f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')

plt.suptitle('So sánh hiệu suất 4 thuật toán', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()


# ── 5. Q-Learning: learning curve ────────────────────────────────────────
window   = 100
smoothed = np.convolve(rewards_log, np.ones(window)/window, mode='valid')

plt.figure(figsize=(10, 4))
plt.plot(rewards_log, alpha=0.3, color='#E74C3C', label='raw')
plt.plot(range(window-1, len(rewards_log)), smoothed,
         color='#E74C3C', lw=2, label=f'moving avg {window}')
plt.title('Q-Learning: Learning Curve', fontweight='bold')
plt.xlabel('Episode'); plt.ylabel('Total Reward')
plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ── 6. Scalability test ───────────────────────────────────────────────────
print('\nScalability test...')
sizes = [11, 21, 31, 41, 51]
scale = {'BFS': [], 'DFS': [], 'A*': []}

for sz in sizes:
    m, s, e = generate_maze(sz, sz, extra_paths=sz*2)
    pb, vb = bfs(m, s, e);   tb = time.time(); bfs(m, s, e);   tb = time.time() - tb
    pd, vd = dfs(m, s, e);   td = time.time(); dfs(m, s, e);   td = time.time() - td
    pa, va = astar(m, s, e); ta = time.time(); astar(m, s, e); ta = time.time() - ta
    scale['BFS'].append({'path': len(pb), 'visited': len(vb), 'time': tb*1000})
    scale['DFS'].append({'path': len(pd), 'visited': len(vd), 'time': td*1000})
    scale['A*'].append( {'path': len(pa), 'visited': len(va), 'time': ta*1000})
    print(f'{sz}x{sz}: BFS={len(pb)} | DFS={len(pd)} | A*={len(pa)} bước')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
style = {'BFS': ('o-', '#3498DB'), 'DFS': ('s-', '#2ECC71'), 'A*': ('^-', '#F39C12')}

for algo, (ls, c) in style.items():
    axes[0].plot(sizes, [r['visited'] for r in scale[algo]], ls, color=c, label=algo, lw=2, ms=8)
    axes[1].plot(sizes, [r['time']    for r in scale[algo]], ls, color=c, label=algo, lw=2, ms=8)

axes[0].set_title('Số ô đã duyệt theo kích thước', fontweight='bold')
axes[0].set_xlabel('Kích thước (NxN)'); axes[0].set_ylabel('Số ô')
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].set_title('Thời gian chạy theo kích thước', fontweight='bold')
axes[1].set_xlabel('Kích thước (NxN)'); axes[1].set_ylabel('Time (ms)')
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.suptitle('Scalability: BFS vs DFS vs A*', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
