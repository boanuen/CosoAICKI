import time
import random
import numpy as np
import matplotlib.pyplot as plt
from maze_gen import generate_maze, plot_maze


# Q-Learning - agent tự học qua thử sai, không cần biết cấu trúc maze trước
def q_learning(maze, start, end, episodes=3000, alpha=0.1, gamma=0.95):
    ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    rows, cols = maze.shape
    Q = np.zeros((rows, cols, 4))  # Q[r][c][action]

    epsilon    = 1.0
    rewards_log = []

    for ep in range(episodes):
        state        = start
        total_reward = 0

        for _ in range(rows * cols * 2):  # giới hạn bước mỗi episode
            r, c = state

            # epsilon-greedy: explore vs exploit
            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                action = int(np.argmax(Q[r, c]))

            dr, dc = ACTIONS[action]
            nr, nc = r + dr, c + dc

            if 0 <= nr < rows and 0 <= nc < cols and maze[nr][nc] == 0:
                next_state = (nr, nc)
            else:
                next_state = state; nr, nc = r, c  # đụng tường

            # reward
            if next_state == end:    reward =  100
            elif next_state == state: reward =   -5   # phạt đụng tường
            else:                     reward = -0.5   # phạt nhẹ mỗi bước

            # Bellman update
            Q[r, c, action] += alpha * (reward + gamma * np.max(Q[nr, nc]) - Q[r, c, action])
            state        = next_state
            total_reward += reward
            if state == end: break

        epsilon = max(0.05, epsilon * 0.995)  # giảm dần epsilon
        rewards_log.append(total_reward)

    return Q, rewards_log


def get_path_from_Q(Q, maze, start, end):
    ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    state, path, visited = start, [start], set([start])

    for _ in range(maze.shape[0] * maze.shape[1]):
        r, c   = state
        dr, dc = ACTIONS[int(np.argmax(Q[r, c]))]
        nr, nc = r + dr, c + dc
        if maze[nr][nc] == 1 or (nr, nc) in visited: break
        state  = (nr, nc)
        path.append(state); visited.add(state)
        if state == end: return path

    return path


if __name__ == '__main__':
    maze, start, end = generate_maze(21, 21, extra_paths=40)

    print('Training...')
    t0 = time.time()
    Q, rewards_log = q_learning(maze, start, end, episodes=3000)
    print(f'Done! {time.time() - t0:.2f}s')

    path = get_path_from_Q(Q, maze, start, end)

    window   = 100
    smoothed = np.convolve(rewards_log, np.ones(window) / window, mode='valid')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(rewards_log, alpha=0.3, color='#E74C3C', label='raw')
    axes[0].plot(range(window - 1, len(rewards_log)), smoothed,
                 color='#E74C3C', lw=2, label=f'avg {window}')
    axes[0].set_title('Q-Learning: Learning Curve')
    axes[0].set_xlabel('Episode'); axes[0].set_ylabel('Total Reward')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    plot_maze(maze, path=path, start=start, end=end,
              title=f'Q-Learning | path: {len(path)} bước', ax=axes[1])
    plt.tight_layout(); plt.show()
    print(f'Q-Learning: {len(path)} bước')
