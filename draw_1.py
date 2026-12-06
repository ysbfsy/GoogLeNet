import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ======================
# 构造损失函数：二次型，经典椭圆等高线
# Loss = 0.5 * [w1 w2] @ A @ [w1;w2]
# ======================
# 左图：A矩阵两个特征值差距巨大 → 椭圆（未归一化）
A_ellipse = np.array([[1, 0],
                      [0, 80]])
# 右图：A接近对角元相等 → 圆形（归一化后）
A_circle = np.array([[1, 0],
                     [0, 1]])

w1 = np.linspace(-2, 2, 100)
w2 = np.linspace(-2, 2, 100)
W1, W2 = np.meshgrid(w1, w2)

def loss_quad(W1,W2,A):
    return 0.5*(A[0,0]*W1**2 + A[1,1]*W2**2)

Loss_ellipse = loss_quad(W1,W2,A_ellipse)
Loss_circle = loss_quad(W1,W2,A_circle)

# ======================
# 梯度下降函数
# ======================
def gd_path(A, start_w1, start_w2, lr, steps):
    w = np.array([start_w1, start_w2])
    path = [w.copy()]
    for _ in range(steps):
        grad = A @ w
        w = w - lr * grad
        path.append(w.copy())
    path = np.array(path)
    pw1, pw2 = path[:,0], path[:,1]
    ploss = loss_quad(pw1, pw2, A)
    return pw1, pw2, ploss

# 左图：椭圆，调学习率制造震荡锯齿
path1_w1, path1_w2, path1_loss = gd_path(A_ellipse, start_w1=1.6, start_w2=1.6, lr=0.022, steps=30)
# 右图：圆形
path2_w1, path2_w2, path2_loss = gd_path(A_circle, start_w1=1.6, start_w2=1.6, lr=0.022, steps=30)

# ======================
# 绘图
# ======================
fig = plt.figure(figsize=(16,7))

# 左图 未归一化，椭圆
ax1 = fig.add_subplot(1,2,1, projection='3d')
surf1 = ax1.plot_surface(W1, W2, Loss_ellipse, cmap='plasma', alpha=0.6)
# 在底面 z=0 画等高线！！
ax1.contour(W1, W2, Loss_ellipse, zdir='z', offset=0, cmap='plasma', linewidths=1.5)

ax1.plot(path1_w1, path1_w2, path1_loss, c='red', lw=2, label="梯度下降路径")
ax1.scatter(path1_w1[0], path1_w2[0], path1_loss[0], c='green', s=60, label='起点')
ax1.scatter(path1_w1[-1], path1_w2[-1], path1_loss[-1], c='blue', s=60, label='终点')

ax1.set_xlabel('w1')
ax1.set_ylabel('w2')
ax1.set_zlabel('Loss')
ax1.set_title("未归一化：椭圆等高线，梯度震荡")
ax1.legend()
ax1.view_init(elev=25, azim=-60)
ax1.set_zlim(0, 120)  # 强制限制z，等高线就能看见了！

# 右图 归一化圆形
ax2 = fig.add_subplot(1,2,2, projection='3d')
surf2 = ax2.plot_surface(W1, W2, Loss_circle, cmap='plasma', alpha=0.6)
ax2.contour(W1, W2, Loss_circle, zdir='z', offset=0, cmap='plasma', linewidths=1.5)

ax2.plot(path2_w1, path2_w2, path2_loss, c='red', lw=2, label="梯度下降路径")
ax2.scatter(path2_w1[0], path2_w2[0], path2_loss[0], c='green', s=60, label='起点')
ax2.scatter(path2_w1[-1], path2_w2[-1], path2_loss[-1], c='blue', s=60, label='终点')

ax2.set_xlabel('w1')
ax2.set_ylabel('w2')
ax2.set_zlabel('Loss')
ax2.set_title("归一化后：圆形等高线，路径更稳定")
ax2.legend()
ax2.view_init(elev=25, azim=-60)
ax2.set_zlim(0, 120)

plt.tight_layout()
plt.show()
