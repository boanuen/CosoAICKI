import time
from collections import deque
from maze_gen import generate_maze, plot_maze


# BFS - dùng queue, duyệt theo từng lớp -> đảm bảo tìm đường ngắn nhất
def bfs(maze, start, end):
    queue   = deque([(start, [start])])
    visited = set([start])

    while queue:
        (r, c), path = queue.popleft()

        if (r, c) == end:
            return path, list(visited)

        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < maze.shape[0] and 0 <= nc < maze.shape[1] \
               and maze[nr][nc] == 0 and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append(((nr, nc), path + [(nr, nc)]))

    return None, list(visited)


if __name__ == '__main__':
    maze, start, end = generate_maze(21, 21, extra_paths=40)

    t0 = time.time()
    path, visited = bfs(maze, start, end)
    elapsed = time.time() - t0

    plot_maze(maze, path=path, visited=visited, start=start, end=end,
              title=f'BFS | path: {len(path)} bước | visited: {len(visited)} ô')
    print(f'BFS: {len(path)} bước | {len(visited)} ô đã duyệt | {elapsed*1000:.3f}ms')
