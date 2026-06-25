import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.widgets import Button, RadioButtons
from collections import deque
import heapq
import time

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

        # --- chọn thuật toán ---
        ax_algo = self.fig.add_axes([0.73, 0.44, 0.24, 0.22])
        ax_algo.set_facecolor('#2d2d44')
        self.rb_algo = RadioButtons(ax_algo, ('BFS', 'DFS', 'A*'),
                                    activecolor='#3498DB')
        ax_algo.set_title('Thuật toán', color='white', fontsize=10, pad=6)
        for label in self.rb_algo.labels:
            label.set_color('white')
            label.set_fontsize(9)
        self.rb_algo.on_clicked(self._on_algo)

        # --- nút bấm ---
        btn_style = {'hovercolor': '#555577'}

        ax_solve = self.fig.add_axes([0.73, 0.33, 0.24, 0.07])
        self.btn_solve = Button(ax_solve, '>> Giai maze', **btn_style)
        ax_solve.set_facecolor('#27AE60')
        self.btn_solve.on_clicked(self._solve)

        ax_clear = self.fig.add_axes([0.73, 0.23, 0.24, 0.07])
        self.btn_clear = Button(ax_clear, 'X  Xoa duong di', **btn_style)
        ax_clear.set_facecolor('#E67E22')
        self.btn_clear.on_clicked(self._clear_path)

        ax_reset = self.fig.add_axes([0.73, 0.13, 0.24, 0.07])
        self.btn_reset = Button(ax_reset, 'R  Reset toan bo', **btn_style)
        ax_reset.set_facecolor('#C0392B')
        self.btn_reset.on_clicked(self._reset)

        ax_fill = self.fig.add_axes([0.73, 0.03, 0.24, 0.07])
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

    # ── Các thuật toán giải ───────────────────────────────────────────────
    def _bfs(self):
        maze, start, end = self.maze, self.start, self.end
        queue   = deque([(start, [start])])
        visited = set([start])
        while queue:
            (r,c), path = queue.popleft()
            if (r,c) == end: return path, list(visited)
            for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr,nc = r+dr, c+dc
                if 0<=nr<ROWS and 0<=nc<COLS and maze[nr][nc]!=WALL \
                   and (nr,nc) not in visited:
                    visited.add((nr,nc))
                    queue.append(((nr,nc), path+[(nr,nc)]))
        return None, list(visited)

    def _dfs(self):
        maze, start, end = self.maze, self.start, self.end
        stack   = [(start, [start])]
        visited = set([start])
        while stack:
            (r,c), path = stack.pop()
            if (r,c) == end: return path, list(visited)
            for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr,nc = r+dr, c+dc
                if 0<=nr<ROWS and 0<=nc<COLS and maze[nr][nc]!=WALL \
                   and (nr,nc) not in visited:
                    visited.add((nr,nc))
                    stack.append(((nr,nc), path+[(nr,nc)]))
        return None, list(visited)

    def _astar(self):
        maze, start, end = self.maze, self.start, self.end
        def h(r,c): return abs(r-end[0]) + abs(c-end[1])
        open_set = [(h(*start), 0, start, [start])]
        visited  = {}
        while open_set:
            f,g,(r,c),path = heapq.heappop(open_set)
            if (r,c) == end: return path, list(visited.keys())
            if (r,c) in visited and visited[(r,c)]<=g: continue
            visited[(r,c)] = g
            for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr,nc = r+dr, c+dc
                if 0<=nr<ROWS and 0<=nc<COLS and maze[nr][nc]!=WALL:
                    ng = g+1
                    heapq.heappush(open_set,(ng+h(nr,nc),ng,(nr,nc),path+[(nr,nc)]))
        return None, list(visited.keys())

    def _solve(self, event=None):
        """Giải maze và tô màu kết quả."""
        self._clear_path()  # xóa kết quả cũ

        t0 = time.perf_counter()
        if self.algo == 'BFS':
            path, visited = self._bfs()
        elif self.algo == 'DFS':
            path, visited = self._dfs()
        else:
            path, visited = self._astar()
        elapsed = (time.perf_counter() - t0) * 1000

        if path is None:
            self.status.set_text('❌ Không tìm được đường! Kiểm tra lại maze.')
            self.status.set_color('#E74C3C')
            self.fig.canvas.draw_idle()
            return

        # tô màu visited và path lên maze (không thay đổi dữ liệu gốc)
        for r,c in visited:
            if self.maze[r][c] == EMPTY and (r,c) not in (self.start, self.end):
                self.maze[r][c] = VISIT
        for r,c in path:
            if (r,c) not in (self.start, self.end):
                self.maze[r][c] = PATH

        self.status.set_text(
            f'✅ {self.algo} | Path: {len(path)} bước | '
            f'Visited: {len(visited)} ô | {elapsed:.2f}ms'
        )
        self.status.set_color('#2ECC71')
        self._draw()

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
