import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import random


def generate_maze(rows, cols, seed=42, extra_paths=0):
    """
    Sinh mê cung bằng Recursive Backtracker (iterative để tránh RecursionError).
    extra_paths: số tường phá thêm -> tạo nhiều lối rẽ hơn.
    """
    random.seed(seed)
    maze = np.ones((rows, cols), dtype=int)  # toàn tường

    # dùng stack thay vì đệ quy để tránh RecursionError trên maze lớn
    stack = [(1, 1)]
    maze[1][1] = 0
    while stack:
        r, c = stack[-1]
        dirs = [(0,2),(0,-2),(2,0),(-2,0)]
        random.shuffle(dirs)
        moved = False
        for dr, dc in dirs:
            nr, nc = r+dr, c+dc
            if 0 < nr < rows-1 and 0 < nc < cols-1 and maze[nr][nc] == 1:
                maze[r+dr//2][c+dc//2] = 0  # phá tường giữa 2 ô
                maze[nr][nc] = 0
                stack.append((nr, nc))
                moved = True
                break
        if not moved:
            stack.pop()  # quay lui nếu không còn hướng nào

    # phá thêm tường ngẫu nhiên để tạo nhiều lối rẽ (imperfect maze)
    if extra_paths > 0:
        walls = [(r,c) for r in range(1,rows-1) for c in range(1,cols-1) if maze[r][c]==1]
        random.shuffle(walls)
        for r,c in walls[:extra_paths]:
            maze[r][c] = 0

    maze[1][0] = 0            # cửa vào
    maze[rows-2][cols-1] = 0  # cửa ra
    return maze, (1,0), (rows-2, cols-1)


def plot_maze(maze, path=None, visited=None, start=None, end=None, title='', ax=None):
    grid = maze.astype(float).copy()

    if visited:
        for r,c in visited:
            if grid[r][c] == 0: grid[r][c] = 0.4   # ô đã duyệt - xanh nhạt
    if path:
        for r,c in path: grid[r][c] = 0.7           # đường đi - vàng
    if start: grid[start[0]][start[1]] = 0.85        # xanh lá
    if end:   grid[end[0]][end[1]]     = 0.95        # đỏ

    colors = ['white','#AED6F1','#F9E79F','#2ECC71','#E74C3C','#2C3E50']
    cmap   = ListedColormap(colors)
    bounds = [-0.01, 0.2, 0.55, 0.78, 0.9, 0.97, 1.01]
    norm   = BoundaryNorm(bounds, cmap.N)

    show = ax is None
    if show: fig, ax = plt.subplots(figsize=(7,7))

    ax.imshow(grid, cmap=cmap, norm=norm, interpolation='nearest')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.axis('off')

    if show: plt.tight_layout(); plt.show()


if __name__ == '__main__':
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    m1, s, e = generate_maze(21, 21, extra_paths=0)
    plot_maze(m1, start=s, end=e, title='Perfect maze (1 đường)', ax=axes[0])
    m2, s, e = generate_maze(21, 21, extra_paths=40)
    plot_maze(m2, start=s, end=e, title='Imperfect maze (40 lối rẽ thêm)', ax=axes[1])
    plt.tight_layout(); plt.show()
    print(f'Start: {s} | End: {e}')
