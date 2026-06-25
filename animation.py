import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap, BoundaryNorm
from collections import deque
import heapq
from maze_gen import generate_maze


# ── Các hàm duyệt trả về TỪNG BƯỚC để animation ──────────────────────────

def bfs_steps(maze, start, end):
    """Trả về list các (visited_so_far, current) theo từng bước duyệt."""
    queue   = deque([(start, [start])])
    visited = set([start])
    steps   = []   # mỗi phần tử: (set visited tính đến bước này, node hiện tại)
    parent  = {start: None}

    while queue:
        (r, c), path = queue.popleft()
        steps.append((set(visited), (r, c), None))

        if (r, c) == end:
            # truy vết đường đi
            return steps, path

        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0<=nr<maze.shape[0] and 0<=nc<maze.shape[1] \
               and maze[nr][nc]==0 and (nr,nc) not in visited:
                visited.add((nr,nc))
                queue.append(((nr,nc), path+[(nr,nc)]))

    return steps, None


def dfs_steps(maze, start, end):
    stack   = [(start, [start])]
    visited = set([start])
    steps   = []

    while stack:
        (r, c), path = stack.pop()
        steps.append((set(visited), (r, c), None))

        if (r, c) == end:
            return steps, path

        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0<=nr<maze.shape[0] and 0<=nc<maze.shape[1] \
               and maze[nr][nc]==0 and (nr,nc) not in visited:
                visited.add((nr,nc))
                stack.append(((nr,nc), path+[(nr,nc)]))

    return steps, None


def astar_steps(maze, start, end):
    def h(r,c): return abs(r-end[0]) + abs(c-end[1])

    open_set = [(h(*start), 0, start, [start])]
    visited  = {}
    steps    = []

    while open_set:
        f, g, (r,c), path = heapq.heappop(open_set)

        if (r,c) in visited and visited[(r,c)] <= g:
            continue
        visited[(r,c)] = g
        steps.append((set(visited.keys()), (r,c), None))

        if (r,c) == end:
            return steps, path

        for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr,nc = r+dr, c+dc
            if 0<=nr<maze.shape[0] and 0<=nc<maze.shape[1] and maze[nr][nc]==0:
                ng = g+1
                heapq.heappush(open_set, (ng+h(nr,nc), ng, (nr,nc), path+[(nr,nc)]))

    return steps, None


def make_animation(maze, start, end, algo_name, steps, path, interval=30):
    """Tạo animation cho 1 thuật toán."""
    cmap   = ListedColormap(['white','#AED6F1','#F9E79F','#2ECC71','#E74C3C','#2C3E50'])
    bounds = [-0.01, 0.2, 0.55, 0.78, 0.9, 0.97, 1.01]
    norm   = BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.axis('off')

    def make_grid(visited_set, current, final_path=None):
        grid = maze.astype(float).copy()
        for r,c in visited_set:
            if grid[r][c] == 0: grid[r][c] = 0.4
        if final_path:
            for r,c in final_path: grid[r][c] = 0.7
        if current:
            grid[current[0]][current[1]] = 0.7  # tô vị trí hiện tại
        grid[start[0]][start[1]] = 0.85
        grid[end[0]][end[1]]     = 0.95
        return grid

    im = ax.imshow(make_grid(set(), start), cmap=cmap, norm=norm, interpolation='nearest')
    title = ax.set_title(f'{algo_name} — Bước 0', fontsize=13, fontweight='bold')

    # thêm phase hiện đường đi sau khi tìm xong (30 frame)
    path_frames = [path] * 30 if path else []

    def update(frame):
        if frame < len(steps):
            visited_set, current, _ = steps[frame]
            grid = make_grid(visited_set, current)
            title.set_text(f'{algo_name} — Đang duyệt... bước {frame+1}/{len(steps)}')
        else:
            # phase hiện đường đi
            grid = make_grid(set(), None, final_path=path)
            title.set_text(f'{algo_name} — Hoàn thành! Path: {len(path)} bước | Visited: {len(steps)} ô')
        im.set_data(grid)
        return [im, title]

    total_frames = len(steps) + 30
    ani = animation.FuncAnimation(fig, update, frames=total_frames,
                                   interval=interval, blit=False, repeat=False)
    plt.tight_layout()
    return fig, ani


# ── Chạy animation 3 thuật toán ──────────────────────────────────────────
ROWS, COLS = 21, 21
maze, START, END = generate_maze(ROWS, COLS, extra_paths=40)

algos = [
    ('BFS', bfs_steps),
    ('DFS', dfs_steps),
    ('A*',  astar_steps),
]

print("Tạo animation... (đóng từng cửa sổ để xem cái tiếp theo)")
for name, step_fn in algos:
    steps, path = step_fn(maze, START, END)
    # giảm số frame để animation không quá dài: lấy mẫu tối đa 300 bước
    if len(steps) > 300:
        idx    = np.linspace(0, len(steps)-1, 300, dtype=int)
        steps  = [steps[i] for i in idx]
    fig, ani = make_animation(maze, START, END, name, steps, path, interval=40)
    plt.show()
    print(f'{name}: {len(path)} bước')

print("Done!")
