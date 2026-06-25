import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap, BoundaryNorm
import random
from maze_gen import generate_maze

# ── Cấu hình ──────────────────────────────────────────────────────────────
ROWS, COLS   = 15, 15   # nhỏ hơn để animation nhanh hơn
EXTRA_PATHS  = 30
SEED         = 42
EPISODES     = 500      # train 500 episodes, record lại để animate
ALPHA        = 0.1
GAMMA        = 0.95
ACTIONS      = [(-1,0),(1,0),(0,-1),(0,1)]  # up down left right

# màu sắc
CMAP   = ListedColormap(['white','#AED6F1','#F9E79F','#2ECC71','#E74C3C',
                          '#9B59B6','#2C3E50'])
BOUNDS = [-0.01, 0.15, 0.35, 0.55, 0.75, 0.88, 0.97, 1.01]
NORM   = BoundaryNorm(BOUNDS, CMAP.N)
# giá trị màu: 0=trắng(đường), 0.2=xanh nhạt, 0.45=vàng(path),
#              0.65=xanh lá(start), 0.82=đỏ(end), 0.93=tím(agent), 1=tường

# ── Sinh maze ─────────────────────────────────────────────────────────────
maze, START, END = generate_maze(ROWS, COLS, seed=SEED, extra_paths=EXTRA_PATHS)


# ── Train Q-Learning và ghi lại snapshot mỗi episode ─────────────────────
def train_and_record(maze, start, end, episodes, alpha, gamma,
                     record_every=5):
    """
    Train Q-Learning và ghi lại:
    - snapshots: vị trí agent qua từng bước trong episode được chọn
    - rewards_log: tổng reward mỗi episode
    - Q_snapshots: Q-table tại các mốc episode
    """
    random.seed(SEED)
    rows, cols = maze.shape
    Q = np.zeros((rows, cols, 4))
    epsilon = 1.0
    rewards_log = []
    snapshots   = []   # list of (episode, list of positions)
    Q_snapshots = []   # Q-table tại mỗi snapshot

    for ep in range(episodes):
        state        = start
        total_reward = 0
        trajectory   = [start]

        for _ in range(rows * cols * 3):
            r, c = state
            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                action = int(np.argmax(Q[r, c]))

            dr, dc = ACTIONS[action]
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and maze[nr][nc] == 0:
                next_state = (nr, nc)
            else:
                next_state = state; nr, nc = r, c

            if next_state == end:    reward =  100
            elif next_state == state: reward =   -5
            else:                     reward = -0.5

            Q[r,c,action] += alpha * (reward + gamma * np.max(Q[nr,nc]) - Q[r,c,action])
            state = next_state
            trajectory.append(state)
            total_reward += reward
            if state == end: break

        epsilon = max(0.05, epsilon * 0.995)
        rewards_log.append(total_reward)

        if ep % record_every == 0 or ep == episodes - 1:
            snapshots.append((ep, trajectory.copy()))
            Q_snapshots.append(Q.copy())

    return Q, rewards_log, snapshots, Q_snapshots


print("Training Q-Learning agent...")
Q_final, rewards_log, snapshots, Q_snaps = train_and_record(
    maze, START, END, EPISODES, ALPHA, GAMMA, record_every=10
)
print(f"Done! {len(snapshots)} snapshots recorded.")


# ── Trích đường đi tối ưu từ Q-table ──────────────────────────────────────
def get_optimal_path(Q, maze, start, end):
    state, path, visited = start, [start], set([start])
    for _ in range(maze.shape[0] * maze.shape[1]):
        r, c   = state
        action = int(np.argmax(Q[r, c]))
        dr, dc = ACTIONS[action]
        nr, nc = r + dr, c + dc
        if maze[nr][nc] == 1 or (nr, nc) in visited: break
        state = (nr, nc); path.append(state); visited.add(state)
        if state == end: return path
    return path


# ── Build frame data ───────────────────────────────────────────────────────
# Phase 1: animate từng snapshot episode (agent đang train)
# Phase 2: animate agent đi theo Q-table tối ưu cuối cùng
optimal_path = get_optimal_path(Q_final, maze, START, END)

# build frames: mỗi frame = (episode, trajectory_step, Q_table, phase)
frames = []
for snap_idx, (ep, traj) in enumerate(snapshots):
    Q_snap = Q_snaps[snap_idx]
    # chỉ lấy tối đa 40 bước đầu của mỗi trajectory để không quá dài
    for step in range(min(len(traj), 40)):
        frames.append({
            'phase': 'train',
            'episode': ep,
            'pos': traj[step],
            'traj_so_far': traj[:step+1],
            'Q': Q_snap,
            'reward': rewards_log[ep],
        })

# phase 2: optimal path
for step in range(len(optimal_path)):
    frames.append({
        'phase': 'optimal',
        'episode': EPISODES,
        'pos': optimal_path[step],
        'traj_so_far': optimal_path[:step+1],
        'Q': Q_final,
        'reward': rewards_log[-1],
    })

print(f"Total frames: {len(frames)}")


# ── Tạo animation ─────────────────────────────────────────────────────────
def make_grid(maze, traj, current_pos, Q=None, show_Q=False):
    grid = maze.astype(float).copy()
    # tô trajectory
    for r, c in traj:
        if grid[r][c] == 0 and (r,c) != START and (r,c) != END:
            grid[r][c] = 0.2
    # tô vị trí hiện tại
    if current_pos and current_pos != START and current_pos != END:
        grid[current_pos[0]][current_pos[1]] = 0.93  # tím = agent
    grid[START[0]][START[1]] = 0.65
    grid[END[0]][END[1]]     = 0.82
    return grid


fig = plt.figure(figsize=(14, 6))
fig.patch.set_facecolor('#1a1a2e')
gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

ax_maze   = fig.add_subplot(gs[0, 0])   # maze + agent
ax_reward = fig.add_subplot(gs[0, 1])   # learning curve realtime
ax_info   = fig.add_subplot(gs[0, 2])   # Q-value heatmap tại vị trí agent

for ax in [ax_maze, ax_reward, ax_info]:
    ax.set_facecolor('#16213e')

# setup maze panel
ax_maze.set_title('Agent đang học...', color='white', fontsize=11, fontweight='bold')
ax_maze.axis('off')
im_maze = ax_maze.imshow(make_grid(maze, [], START), cmap=CMAP, norm=NORM,
                          interpolation='nearest')

# legend nhỏ
import matplotlib.patches as mpatches
legend_items = [
    mpatches.Patch(color='#2ECC71', label='Start'),
    mpatches.Patch(color='#E74C3C', label='End'),
    mpatches.Patch(color='#9B59B6', label='Agent'),
    mpatches.Patch(color='#AED6F1', label='Đã đi qua'),
]
ax_maze.legend(handles=legend_items, loc='lower right', fontsize=7,
               facecolor='#2d2d44', labelcolor='white', framealpha=0.8)

# setup reward panel
ax_reward.set_title('Learning Curve', color='white', fontsize=10, fontweight='bold')
ax_reward.set_xlabel('Episode', color='#AED6F1', fontsize=8)
ax_reward.set_ylabel('Total Reward', color='#AED6F1', fontsize=8)
ax_reward.tick_params(colors='#AED6F1', labelsize=7)
ax_reward.set_xlim(0, EPISODES)
ax_reward.set_ylim(min(rewards_log) * 1.1, max(rewards_log) * 1.1 + 10)
ax_reward.grid(alpha=0.2, color='white')
for spine in ax_reward.spines.values(): spine.set_color('#444466')
line_reward, = ax_reward.plot([], [], color='#E74C3C', lw=1.5, alpha=0.6, label='raw')
line_avg,    = ax_reward.plot([], [], color='#F39C12', lw=2, label='avg 50')
vline = ax_reward.axvline(0, color='white', lw=1, alpha=0.5)
ax_reward.legend(fontsize=7, facecolor='#2d2d44', labelcolor='white')

# setup Q-value panel
ax_info.set_title('Q-values tại vị trí agent', color='white', fontsize=10, fontweight='bold')
ax_info.set_facecolor('#16213e')
action_labels = ['↑ UP', '↓ DOWN', '← LEFT', '→ RIGHT']
q_bars = ax_info.bar(action_labels, [0,0,0,0],
                     color=['#3498DB','#2ECC71','#F39C12','#E74C3C'],
                     edgecolor='white', linewidth=0.5)
ax_info.set_ylim(-10, 110)
ax_info.tick_params(colors='#AED6F1', labelsize=8)
ax_info.set_ylabel('Q-value', color='#AED6F1', fontsize=8)
for spine in ax_info.spines.values(): spine.set_color('#444466')
ax_info.grid(axis='y', alpha=0.2, color='white')
txt_best = ax_info.text(0.5, 0.92, '', transform=ax_info.transAxes,
                         ha='center', color='#F9E79F', fontsize=9, fontweight='bold')

txt_episode  = fig.text(0.01, 0.96, '', color='#AED6F1', fontsize=9)
txt_epsilon  = fig.text(0.01, 0.91, '', color='#F39C12', fontsize=9)
txt_step     = fig.text(0.01, 0.86, '', color='white',   fontsize=9)


def update(i):
    if i >= len(frames): return
    f   = frames[i]
    ep  = f['episode']
    pos = f['pos']
    traj= f['traj_so_far']
    Q   = f['Q']

    # cập nhật maze
    grid = make_grid(maze, traj, pos)
    im_maze.set_data(grid)

    if f['phase'] == 'train':
        ax_maze.set_title(f"Episode {ep}/{EPISODES} — Agent đang train",
                          color='#AED6F1', fontsize=10, fontweight='bold')
    else:
        ax_maze.set_title(f"Optimal path ({len(optimal_path)} bước)",
                          color='#2ECC71', fontsize=10, fontweight='bold')

    # cập nhật learning curve
    ep_idx = min(ep, len(rewards_log) - 1)
    xs = list(range(ep_idx + 1))
    ys = rewards_log[:ep_idx + 1]
    line_reward.set_data(xs, ys)
    if len(ys) >= 50:
        avg = np.convolve(ys, np.ones(50)/50, mode='valid')
        line_avg.set_data(range(49, len(ys)), avg)
    vline.set_xdata([ep_idx])

    # cập nhật Q-value bars
    r, c = pos
    q_vals = Q[r, c]
    for bar, qv in zip(q_bars, q_vals):
        bar.set_height(max(qv, 0))
    best_action = int(np.argmax(q_vals))
    txt_best.set_text(f"Best: {action_labels[best_action]} (Q={q_vals[best_action]:.1f})")

    # epsilon tại episode này
    eps_now = max(0.05, 1.0 * (0.995 ** ep))
    txt_episode.set_text(f"Episode: {ep}/{EPISODES}")
    txt_epsilon.set_text(f"ε (epsilon): {eps_now:.3f}  {'[khám phá]' if eps_now > 0.5 else '[khai thác]'}")
    txt_step.set_text(f"Bước: {len(traj)}")

    return [im_maze, line_reward, line_avg, vline, txt_best,
            txt_episode, txt_epsilon, txt_step] + list(q_bars)


ani = animation.FuncAnimation(fig, update, frames=len(frames),
                               interval=80, blit=False, repeat=False)

plt.suptitle('Q-Learning Agent — Maze Solver', color='white',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
print("Hiển thị animation... (đợi agent học xong sẽ thấy optimal path)")
plt.show()
