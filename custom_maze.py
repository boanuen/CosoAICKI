import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.widgets import Button, RadioButtons
from collections import deque
import heapq
import time
from bfs_solver import bfs
from dfs_solver import dfs
from astar_solver import astar
from qlearning_solver import q_learning, get_path_from_Q

# ── Cấu hình ──────────────────────────────────────────────────────────────
ROWS, COLS = 21, 21   # kích thước grid
CELL = 1              # kích thước mỗi ô

# ── Màu sắc ───────────────────────────────────────────────────────────────
COLORS = ['white', '#AED6F1', '#F9E79F', '#2ECC71', '#E74C3C', '#2C3E50']
CMAP   = ListedColormap(COLORS)
BOUNDS = [-0.01, 0.2, 0.55, 0.78, 0.9, 0.97, 1.01]
NORM   = BoundaryNorm(BOUNDS, CMAP.N)

# giá trị grid
EMPTY = 0.0
WALL  = 1.0
PATH  = 0.7
VISIT = 0.4
START_VAL = 0.85
END_VAL   = 0.95


class MazeEditor:
    def __init__(self):
        # bắt đầu toàn tường
        self.maze  = np.ones((ROWS, COLS), dtype=float)
        self.start = (1, 1)
        self.end   = (ROWS - 2, COLS - 2)
        self.mode  = 'wall'   # wall / erase / start / end
        self.algo  = 'BFS'
        self.drawing = False  # đang giữ chuột

        self._build_ui()
        self._draw()

    def _build_ui(self):
        self.fig = plt.figure(figsize=(11, 8))
        self.fig.patch.set_facecolor('#1e1e2e')

        # vùng maze chiếm 75% chiều ngang
        self.ax = self.fig.add_axes([0.02, 0.12, 0.68, 0.82])
        self.ax.set_facecolor('#2C3E50')
        self.ax.set_title('Custom Maze Editor', color='white',
                          fontsize=13, fontweight='bold', pad=10)

        # thanh công cụ bên phải
        # --- chế độ vẽ ---
        ax_mode = self.fig.add_axes([0.73, 0.70, 0.24, 0.22])
        ax_mode.set_facecolor('#2d2d44')
        self.rb_mode = RadioButtons(ax_mode,
            ('Vẽ tường', 'Xóa tường', 'Đặt Start', 'Đặt End'),
            activecolor='#E74C3C')
        ax_mode.set_title('Chế độ', color='white', fontsize=10, pad=6)
        for label in self.rb_mode.labels:
            label.set_color('white')
            label.set_fontsize(9)
        self.rb_mode.on_clicked(self._on_mode)

        # --- các nút thuật toán (4 nút) ---
        ax_bfs = self.fig.add_axes([0.73, 0.62, 0.24, 0.06])
        ax_bfs.set_facecolor('#27AE60')
        self.btn_bfs = Button(ax_bfs, 'BFS', color=ax_bfs.get_facecolor(), hovercolor='#55C57A')
        self.btn_bfs.on_clicked(self._solve_bfs)

        ax_dfs = self.fig.add_axes([0.73, 0.54, 0.24, 0.06])
        ax_dfs.set_facecolor('#F39C12')
        self.btn_dfs = Button(ax_dfs, 'DFS', color=ax_dfs.get_facecolor(), hovercolor='#F7B955')
        self.btn_dfs.on_clicked(self._solve_dfs)

        ax_ast = self.fig.add_axes([0.73, 0.46, 0.24, 0.06])
        ax_ast.set_facecolor('#3498DB')
        self.btn_astar = Button(ax_ast, 'A*', color=ax_ast.get_facecolor(), hovercolor='#6FB4FF')
        self.btn_astar.on_clicked(self._solve_astar)

        ax_ql = self.fig.add_axes([0.73, 0.38, 0.24, 0.06])
        ax_ql.set_facecolor('#E74C3C')
        self.btn_qlearn = Button(ax_ql, 'Q-Learning', color=ax_ql.get_facecolor(), hovercolor='#FF7A7A')
        self.btn_qlearn.on_clicked(self._solve_qlearning)

        # nút chạy cả 4 thuật toán và so sánh
        ax_compare = self.fig.add_axes([0.73, 0.29, 0.24, 0.06])
        ax_compare.set_facecolor('#8E44AD')
        self.btn_compare = Button(ax_compare, 'So sánh 4 thuật toán', color=ax_compare.get_facecolor(), hovercolor='#AA72D6')
        self.btn_compare.on_clicked(self._compare_all)

        # --- nút bấm ---
        btn_style = {'hovercolor': '#555577'}

        ax_clear = self.fig.add_axes([0.73, 0.20, 0.24, 0.06])
        self.btn_clear = Button(ax_clear, 'X  Xoa duong di', **btn_style)
        ax_clear.set_facecolor('#E67E22')
        self.btn_clear.on_clicked(self._clear_path)

        ax_reset = self.fig.add_axes([0.73, 0.12, 0.24, 0.06])
        self.btn_reset = Button(ax_reset, 'R  Reset toan bo', **btn_style)
        ax_reset.set_facecolor('#C0392B')
        self.btn_reset.on_clicked(self._reset)

        ax_fill = self.fig.add_axes([0.73, 0.04, 0.24, 0.06])
        self.btn_fill = Button(ax_fill, 'O  Xoa het tuong', **btn_style)
        ax_fill.set_facecolor('#2980B9')
        self.btn_fill.on_clicked(self._fill_empty)

        # --- status bar ---
        self.status = self.fig.text(0.02, 0.03, 'Click để vẽ tường | Giữ chuột để vẽ liên tục',
                                    color='#AED6F1', fontsize=9)

        # sự kiện chuột
        self.fig.canvas.mpl_connect('button_press_event',   self._on_press)
        self.fig.canvas.mpl_connect('button_release_event', self._on_release)
        self.fig.canvas.mpl_connect('motion_notify_event',  self._on_drag)

    def _draw(self):
        """Vẽ lại toàn bộ grid."""
        grid = self.maze.copy()
        grid[self.start[0]][self.start[1]] = START_VAL
        grid[self.end[0]][self.end[1]]     = END_VAL

        self.ax.clear()
        self.ax.imshow(grid, cmap=CMAP, norm=NORM, interpolation='nearest')

        # vẽ lưới
        for i in range(COLS + 1):
            self.ax.axvline(i - 0.5, color='#444466', lw=0.4)
        for i in range(ROWS + 1):
            self.ax.axhline(i - 0.5, color='#444466', lw=0.4)

        self.ax.set_xlim(-0.5, COLS - 0.5)
        self.ax.set_ylim(ROWS - 0.5, -0.5)
        self.ax.set_xticks([]); self.ax.set_yticks([])

        # legend
        legend = [
            mpatches.Patch(color='white',   label='Đường đi'),
            mpatches.Patch(color='#2C3E50', label='Tường'),
            mpatches.Patch(color='#2ECC71', label='Start'),
            mpatches.Patch(color='#E74C3C', label='End'),
            mpatches.Patch(color='#AED6F1', label='Đã duyệt'),
            mpatches.Patch(color='#F9E79F', label='Đường tìm được'),
        ]
        self.ax.legend(handles=legend, loc='upper right', fontsize=7,
                       facecolor='#2d2d44', labelcolor='white', framealpha=0.8)
        self.ax.set_title('Custom Maze Editor — Click/kéo để vẽ',
                          color='white', fontsize=12, fontweight='bold')
        self.fig.canvas.draw_idle()

    def _cell_from_event(self, event):
        """Chuyển tọa độ pixel sang (row, col) của grid."""
        if event.inaxes != self.ax:
            return None
        c = int(round(event.xdata))
        r = int(round(event.ydata))
        if 0 <= r < ROWS and 0 <= c < COLS:
            return (r, c)
        return None

    def _apply_mode(self, cell):
        """Áp dụng chế độ vẽ hiện tại lên ô cell."""
        r, c = cell
        if self.mode == 'wall':
            if cell != self.start and cell != self.end:
                self.maze[r][c] = WALL
        elif self.mode == 'erase':
            self.maze[r][c] = EMPTY
        elif self.mode == 'start':
            self.maze[self.start[0]][self.start[1]] = EMPTY  # xóa start cũ
            self.start = cell
            self.maze[r][c] = EMPTY
            self.mode = 'wall'  # tự về chế độ wall sau khi đặt
            self.rb_mode.set_active(0)
        elif self.mode == 'end':
            self.maze[self.end[0]][self.end[1]] = EMPTY
            self.end = cell
            self.maze[r][c] = EMPTY
            self.mode = 'wall'
            self.rb_mode.set_active(0)

    def _on_press(self, event):
        self.drawing = True
        cell = self._cell_from_event(event)
        if cell:
            self._apply_mode(cell)
            self._draw()

    def _on_release(self, event):
        self.drawing = False

    def _on_drag(self, event):
        if not self.drawing:
            return
        cell = self._cell_from_event(event)
        if cell and self.mode in ('wall', 'erase'):
            self._apply_mode(cell)
            self._draw()

    def _on_mode(self, label):
        mapping = {'Vẽ tường': 'wall', 'Xóa tường': 'erase',
                   'Đặt Start': 'start', 'Đặt End': 'end'}
        self.mode = mapping[label]

    def _on_algo(self, label):
        self.algo = label

    # Wrapper to run external solvers with a clean copy of maze
    def _run_solver(self, solver_name):
        # create binary maze (0 free, 1 wall) from current editor state
        base = (self.maze == WALL).astype(int)
        start, end = self.start, self.end

        if solver_name == 'BFS':
            t0 = time.perf_counter(); path, visited = bfs(base, start, end); elapsed = (time.perf_counter()-t0)*1000
        elif solver_name == 'DFS':
            t0 = time.perf_counter(); path, visited = dfs(base, start, end); elapsed = (time.perf_counter()-t0)*1000
        elif solver_name == 'A*':
            t0 = time.perf_counter(); path, visited = astar(base, start, end); elapsed = (time.perf_counter()-t0)*1000
        elif solver_name == 'Q-Learning':
            # train Q-learning then infer path
            t0 = time.perf_counter(); Q, rewards = q_learning(base, start, end, episodes=3000); t_train = (time.perf_counter()-t0)
            t0 = time.perf_counter(); path = get_path_from_Q(Q, base, start, end); elapsed = (time.perf_counter()-t0)*1000
            visited = None
            elapsed = elapsed + t_train*1000
        else:
            return None, None, 0

        return path, visited, elapsed

    def _show_result(self, path, visited, algo, elapsed):
        # clear previous path colors but keep walls
        self._clear_path()
        if path is None:
            self.status.set_text(f'❌ {algo}: Không tìm được đường!')
            self.status.set_color('#E74C3C')
            self._draw(); return

        # mark visited
        if visited:
            for r,c in visited:
                if self.maze[r][c] == EMPTY and (r,c) not in (self.start, self.end):
                    self.maze[r][c] = VISIT
        # mark path
        for r,c in path:
            if (r,c) not in (self.start, self.end):
                self.maze[r][c] = PATH

        self.status.set_text(f'✅ {algo} | Path: {len(path)} bước | Visited: {len(visited) if visited else "N/A"} | {elapsed:.2f}ms')
        self.status.set_color('#2ECC71')
        self._draw()

    # ── Các thuật toán giải ───────────────────────────────────────────────
    # removed inline BFS/DFS/A* implementations in favor of solver modules

    def _solve(self, event=None):
        # kept for compatibility but now not used (individual buttons used instead)
        return

    # per-algo callbacks
    def _solve_bfs(self, event=None):
        path, visited, elapsed = self._run_solver('BFS')
        self._show_result(path, visited, 'BFS', elapsed)

    def _solve_dfs(self, event=None):
        path, visited, elapsed = self._run_solver('DFS')
        self._show_result(path, visited, 'DFS', elapsed)

    def _solve_astar(self, event=None):
        path, visited, elapsed = self._run_solver('A*')
        self._show_result(path, visited, 'A*', elapsed)

    def _solve_qlearning(self, event=None):
        path, visited, elapsed = self._run_solver('Q-Learning')
        self._show_result(path, visited, 'Q-Learning', elapsed)

    def _compare_all(self, event=None):
        # run BFS, DFS, A*, Q-Learning and show comparison plots and bar charts
        base = (self.maze == WALL).astype(int)
        start, end = self.start, self.end

        # run three classical algorithms
        t0 = time.time(); path_bfs, vis_bfs = bfs(base, start, end); t_bfs = (time.time()-t0)
        t0 = time.time(); path_dfs, vis_dfs = dfs(base, start, end); t_dfs = (time.time()-t0)
        t0 = time.time(); path_astar, vis_astar = astar(base, start, end); t_ast = (time.time()-t0)

        # Q-Learning (train + infer)
        t0 = time.time(); Q, rewards_log = q_learning(base, start, end, episodes=3000); t_train = (time.time()-t0)
        t0 = time.time(); path_ql = get_path_from_Q(Q, base, start, end); t_ql = (time.time()-t0)

        # 2x2 maze plots
        fig, axes = plt.subplots(2,2, figsize=(12,12))
        from maze_gen import plot_maze
        configs = [
            (path_bfs, vis_bfs, f'BFS | {len(path_bfs)} bước | {len(vis_bfs)} ô'),
            (path_dfs, vis_dfs, f'DFS | {len(path_dfs)} bước | {len(vis_dfs)} ô'),
            (path_astar, vis_astar, f'A*  | {len(path_astar)} bước | {len(vis_astar)} ô'),
            (path_ql, None,      f'Q-Learning | {len(path_ql)} bước'),
        ]
        for ax, (path, vis, title) in zip(axes.flatten(), configs):
            plot_maze(base, path=path, visited=vis, start=start, end=end, title=title, ax=ax)
        plt.suptitle('So sánh 4 thuật toán giải mê cung', fontsize=14, fontweight='bold')
        plt.tight_layout(); plt.show()

        # quantitative comparison
        algos = ['BFS','DFS','A*','Q-Learning']
        colors = ['#3498DB', '#2ECC71', '#F39C12', '#E74C3C']
        path_lens = [len(path_bfs), len(path_dfs), len(path_astar), len(path_ql)]
        vis_counts = [len(vis_bfs), len(vis_dfs), len(vis_astar), 0]
        times_ms = [t_bfs*1000, t_dfs*1000, t_ast*1000, (t_train+t_ql)*1000]

        fig, axes = plt.subplots(1,3, figsize=(15,5))
        bars = axes[0].bar(algos, path_lens, color=colors, edgecolor='black')
        axes[0].set_title('Độ dài đường đi (bước)')
        for bar, val in zip(bars, path_lens): axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, str(val), ha='center')

        bars2 = axes[1].bar(algos[:3], vis_counts[:3], color=colors[:3], edgecolor='black')
        axes[1].set_title('Số ô đã duyệt')
        for bar, val in zip(bars2, vis_counts[:3]): axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, str(val), ha='center')

        bars3 = axes[2].bar(algos, times_ms, color=colors, edgecolor='black')
        axes[2].set_title('Thời gian chạy (ms)')
        for bar, val in zip(bars3, times_ms): axes[2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0001, f'{val:.3f}', ha='center', fontsize=9)

        plt.suptitle('So sánh hiệu suất 4 thuật toán', fontsize=14, fontweight='bold')
        plt.tight_layout(); plt.show()

    def _clear_path(self, event=None):
        """Xóa đường đi và vùng đã duyệt, giữ nguyên tường."""
        self.maze[self.maze == PATH]  = EMPTY
        self.maze[self.maze == VISIT] = EMPTY
        self.status.set_text('Đã xóa đường đi.')
        self.status.set_color('#AED6F1')
        self._draw()

    def _reset(self, event=None):
        """Reset toàn bộ về trạng thái ban đầu (toàn tường)."""
        self.maze  = np.ones((ROWS, COLS), dtype=float)
        self.start = (1, 1)
        self.end   = (ROWS-2, COLS-2)
        self.status.set_text('Đã reset. Bắt đầu vẽ mê cung mới!')
        self.status.set_color('#AED6F1')
        self._draw()

    def _fill_empty(self, event=None):
        """Xóa toàn bộ tường, chỉ còn viền ngoài."""
        self.maze = np.zeros((ROWS, COLS), dtype=float)
        # giữ viền ngoài là tường
        self.maze[0,:]  = WALL; self.maze[-1,:] = WALL
        self.maze[:,0]  = WALL; self.maze[:,-1] = WALL
        self.status.set_text('Đã xóa tường. Vẽ tường để tạo mê cung!')
        self.status.set_color('#AED6F1')
        self._draw()

    def show(self):
        plt.show()


if __name__ == '__main__':
    print("Hướng dẫn:")
    print("  - Chọn 'Vẽ tường' rồi click/kéo để vẽ tường")
    print("  - Chọn 'Xóa tường' để xóa")
    print("  - Chọn 'Đặt Start/End' rồi click vào ô muốn đặt")
    print("  - Chọn thuật toán rồi bấm '▶ Giải maze'")
    print("  - Bấm '□ Xóa toàn bộ tường' để có maze trống rồi vẽ tường vào")
    editor = MazeEditor()
    editor.show()
