import time
from maze_gen import generate_maze, plot_maze


# DFS - dùng stack, đi sâu nhất có thể trước -> không đảm bảo đường ngắn nhất
def dfs(maze, start, end):
    stack   = [(start, [start])]
    visited = set([start])

    while stack:
        (r, c), path = stack.pop()  # khác BFS: lấy từ cuối thay vì đầu

        if (r, c) == end:
            return path, list(visited)

        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < maze.shape[0] and 0 <= nc < maze.shape[1] \
               and maze[nr][nc] == 0 and (nr, nc) not in visited:
                visited.add((nr, nc))
                stack.append(((nr, nc), path + [(nr, nc)]))

    return None, list(visited)


if __name__ == '__main__':
    maze, start, end = generate_maze(21, 21, extra_paths=40)

    t0 = time.time()
    path, visited = dfs(maze, start, end)
    elapsed = time.time() - t0

    plot_maze(maze, path=path, visited=visited, start=start, end=end,
              title=f'DFS | path: {len(path)} bước | visited: {len(visited)} ô')
    print(f'DFS: {len(path)} bước | {len(visited)} ô đã duyệt | {elapsed*1000:.3f}ms')
