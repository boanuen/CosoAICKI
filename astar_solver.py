import time
import heapq
from maze_gen import generate_maze, plot_maze


# A* - kết hợp chi phí thực g(n) + heuristic h(n) (Manhattan distance)
# nhanh hơn BFS vì heuristic giúp ưu tiên hướng đi gần đích trước
def astar(maze, start, end):
    def h(r, c):
        return abs(r - end[0]) + abs(c - end[1])  # Manhattan distance

    open_set = [(h(*start), 0, start, [start])]
    visited  = {}  # lưu g tốt nhất đã biết cho mỗi ô

    while open_set:
        f, g, (r, c), path = heapq.heappop(open_set)

        if (r, c) == end:
            return path, list(visited.keys())

        if (r, c) in visited and visited[(r, c)] <= g:
            continue  # đã có đường tốt hơn đến ô này rồi
        visited[(r, c)] = g

        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < maze.shape[0] and 0 <= nc < maze.shape[1] and maze[nr][nc] == 0:
                ng = g + 1
                heapq.heappush(open_set, (ng + h(nr, nc), ng, (nr, nc), path + [(nr, nc)]))

    return None, list(visited.keys())


if __name__ == '__main__':
    maze, start, end = generate_maze(21, 21, extra_paths=40)

    t0 = time.time()
    path, visited = astar(maze, start, end)
    elapsed = time.time() - t0

    plot_maze(maze, path=path, visited=visited, start=start, end=end,
              title=f'A* | path: {len(path)} bước | visited: {len(visited)} ô')
    print(f'A*: {len(path)} bước | {len(visited)} ô đã duyệt | {elapsed*1000:.3f}ms')
