import numpy as np
from matplotlib import pyplot as plt


def test_np_where():
    """
    基础用法：返回满足条件的索引
    :return:
    """
    arr = np.array([10, 20, 30, 40, 50, 30, 60])
    indices = np.where(arr == 30)
    # <class 'tuple'>，注意逗号，是单元素元组
    print(type(indices))
    # 1
    print(len(indices))
    # (array([2, 5], dtype=int64),)
    print(f"元素等于30的索引: {indices}")
    # [2 5]
    print(f"元素等于30的索引 0: {indices[0]}")

    """
    二维数组中的条件索引
    """
    matrix = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])

    #
    two_dim = np.where(matrix > 5)
    # 二维数组中的条件索引: (array([1, 2, 2, 2], dtype=int64), array([2, 0, 1, 2], dtype=int64))
    print(f"二维数组中的条件索引: {two_dim}")
    # 二维数组中的条件索引 0 : [1 2 2 2]
    print(f"二维数组中的条件索引 0 : {two_dim[0]}")
    # 二维数组中的条件索引 1: [2 0 1 2]
    print(f"二维数组中的条件索引 1: {two_dim[1]}")

    row, col = np.where(matrix > 5)
    # 输出: 大于5的元素位置: 行=[1 2 2 2], 列=[2 0 1 2]
    print(f"大于5的元素位置: 行={row}, 列={col}")

    """
    条件替换（类似三目运算）
    """
    scores = np.array([55, 78, 92, 45, 88, 60])
    result = np.where(scores >= 60, "及格", "不及格")
    # 输出: 成绩结果: ['不及格' '及格' '及格' '不及格' '及格' '及格']
    print(f"成绩结果: {result}")

    """
    多条件组合
    """
    values = np.array([12, 25, 8, 42, 33, 17])
    mask = np.where((values > 10) & (values < 30))
    print(f"介于10和30之间的值索引: {mask}, 值: {values[mask]}")
    # 输出: 介于10和30之间的值索引: (array([0, 1, 5], dtype=int64),), 值: [12 25 17]

    """
    最实用的场景：配合聚类结果使用
    """
    clusters = np.array([2, 0, 1, 0, 0, 2, 1, 1, 0, 2])

    # 找出所有属于簇0的元素
    cluster_0_indices = np.where(clusters == 0)[0]

    # 输出: 簇0的元素原始位置: [1 3 4 8]
    print(f"\n簇0的元素原始位置: {cluster_0_indices}")

    # 取前2个，类似书本里的用法
    for i, idx in enumerate(cluster_0_indices[:2]):
        # 输出:  簇0第1个元素 -> 原数组第1个位置
        #       簇0第2个元素 -> 原数组第3个位置
        print(f"  簇0第{i + 1}个元素 -> 原数组第{idx}个位置")


def test_np_argmax():
    """
    寻找最大值的索引位置
    :return:
    """
    # 3个类别的预测得分（或概率）
    scores = np.array([0.15, 0.72, 0.13])

    # 寻找最大值的索引
    best_class = np.argmax(scores)

    print("最大值的索引位置是:", best_class)
    # 输出: 1  （因为 0.72 最大，排在索引 1 的位置）

    # 映射回具体标签
    labels = ["科技", "体育", "娱乐"]
    print("预测的类别是:", labels[best_class])


def test_np_argmax_axis():
    import numpy as np

    # 模拟 3 张图片在 4 个类别上的得分矩阵
    y_batch = np.array([
        [0.1, 0.8, 0.05, 0.05],  # 图片 0 的得分 (最大值是 0.8，在索引 1)
        [0.2, 0.1, 0.6, 0.1],  # 图片 1 的得分 (最大值是 0.6，在索引 2)
        [0.7, 0.1, 0.1, 0.1]  # 图片 2 的得分 (最大值是 0.7，在索引 0)
    ])

    """
    axis=1 横向扫描（从左到右），看的是列
    [0.1, 0.8, 0.05, 0.05]  ──横向找最大──> 0.8 (索引 1)
    [0.2, 0.1, 0.6,  0.1 ]  ──横向找最大──> 0.6 (索引 2)
    [0.7, 0.1, 0.1,  0.1 ]  ──横向找最大──> 0.7 (索引 0)
    """
    p_row = np.argmax(y_batch, axis=1)
    print(p_row)  # [1 2 0]

    """
    axis=0 纵向扫描（从上到下），看的是行
      ↓    ↓    ↓    ↓
    [0.1, 0.8, 0.05, 0.05]
    [0.2, 0.1, 0.6,  0.1 ]
    [0.7, 0.1, 0.1,  0.1 ]
      │    │    │    │
      │    │    │    └─ 纵向最大 0.1 (第 1 行和第 2 行并列，返回第一个遇到的索引 1)
      │    │    └─ 纵向最大 0.6 (在第 1 行 -> 索引 1)
      │    └─ 纵向最大 0.8 (在第 0 行 -> 索引 0)
      └─ 纵向最大 0.7 (在第 2 行 -> 索引 2)
    """
    p_col = np.argmax(y_batch, axis=0)
    print(p_col)  # [2, 0, 1, 1]


def test_np_zeros():
    """
    用来创建全零数组（矩阵）的函数
    :return:
    """

    print(np.zeros(2))  # [0. 0.]

    """
    [[0. 0. 0.]
    [0. 0. 0.]]
    """
    # 创建一个 2 行 3 列的二维全零矩阵
    print(np.zeros((2, 3)))

    # 指定数据类型
    print(np.zeros(2, dtype=int))  # [0 0]


def test_np_arange():
    """
    生成一个等差数列
    靠步长控制间隔

    特点：
    包含头，包含尾
    :return:
    """

    # 使用 np.arange 生成一个包含 12 个元素的一维数组 (从 0 到 11)
    arr_1d = np.arange(12)
    # 一维数组：[ 0  1  2  3  4  5  6  7  8  9 10 11]
    print(f"一维数组：{arr_1d}")
    print(arr_1d.shape)  # (12,)

    # [ 0  2  4  6  8 10]
    print(np.arange(0, 12, 2))


def test_np_linespace():
    """
    生成一个等差数列
    靠数量控制间隔

    特点：
    包含头包含尾
    是一个浮点数
    :return:
    """
    # [ 0.   2.4  4.8  7.2  9.6 12. ]
    print(np.linspace(0, 12, 6))


def test_np_meshgrid():
    """
    生成网格，组成矩阵
    :return:
    """
    nx, ny = (3, 2)
    x = np.linspace(0, 1, nx)  # x轴3等分，x轴是3条垂直与x轴的线
    y = np.linspace(0, 1, ny)  # y轴2等分，y轴是2条垂直于y轴的线

    # [0.  0.5 1. ]
    print(x)
    # print(x.shape)  # (3,)

    # [0. 1.]
    print(y)
    # print(y.shape)  # (2,)

    """
    由2个网格的数字两两组合，组成一个矩阵，主要是为了NumPy方便计算
    mesh网格的形状：
    - 3条垂直与x轴的线
    - 2条垂直于y轴的线
    结果是就 2行 3列

    解析说明：
    1.为什么要拆成两个？
    当你要计算高度 Z 时，计算机需要把这两个矩阵相同位置的数字拼在一起，组成一个坐标点 (x, y)
    
    2.比如看矩阵中第2行、第2列的位置：
    X 里的数字是 0.5
    y 里的数字是 1
    它们俩一组合，就成功锁定了平面上的一个采样点：(0.5, 1)
    
    这样一来，两个 2×3 的矩阵里的所有位置一一对应，就穷举出了空间中所有的 (2 times 3 = 6) 个坐标点：
    (0,0), (0.5,0), (1,0)
    (0,1), (0.5,1), (1,1)
    
    """
    xv, yv = np.meshgrid(x, y)

    """
    竖着看，shape的行是有y决定的
    
    [[0.  0.5 1. ]
    [0.  0.5 1. ]]
    """
    print(xv)

    """
    横着看，shape的列是有x决定的
    
    [[0. 0. 0.]
    [1. 1. 1.]]
    """
    print(yv)

    # plt.plot(xv, yv)
    plt.plot(xv, yv, marker='o', color='k', linestyle='none')
    plt.show()


def test_np_meshgrid_sparse():
    """
    稀疏网格
    :return:
    """
    nx, ny = (3, 2)
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)

    xv, yv = np.meshgrid(x, y)

    """
    [[0.  0.5 1. ]
    [0.  0.5 1. ]]
    """
    print(xv)
    print(xv.shape)  # (2, 3)

    """
    [[0. 0. 0.]
    [1. 1. 1.]]
    """
    print(yv)
    print(yv.shape)  # (2, 3)

    zz = np.sqrt(xv ** 2 + yv ** 2)

    # 稀疏网格
    xv, yv = np.meshgrid(x, y, sparse=True)

    """
    [[0.  0.5 1. ]]
    """
    print(xv)
    print(xv.shape)  # (1, 3)

    """
    [[0.]
    [1.]]
    """
    print(yv)
    print(yv.shape)  # (2, 1)

    zs = np.sqrt(xv ** 2 + yv ** 2)
    print(np.array_equal(zz, zs))  # True


def test_np_meshgrid_contourf():
    x = np.linspace(-5, 5, 101)
    y = np.linspace(-5, 5, 101)

    xx, yy = np.meshgrid(x, y)

    # 开根号
    zz = np.sqrt(xx ** 2 + yy ** 2)

    # print(xx.shape)  # ((101, 101)
    # print(yy.shape)  # ((101, 101)

    # 稀疏矩阵
    # xv, yv = np.meshgrid(x, y, sparse=True)
    # zs = np.sqrt(xv ** 2 + yv ** 2)
    # print(zz.shape)  # ((101, 101)

    """
    绘制点
    """
    # plt.plot(xx, yy, marker='o', color='k', linestyle='none')

    """
    绘制颜色填充的等高线
    这个函数比普通的 plt.contour 多个一个 f（代表 Filled，即填充）
    
    它不仅会把高度相同的点用线条连起来，还会在这些等高线之间的区域，自动涂上不同的颜色渐变
    """
    plt.contourf(xx, yy, zz)
    # plt.contourf(xx, yy, zs)

    """
    锁定横纵坐标轴的物理比例
    作用：它强行规定 “X 轴上的 1 个单位长度，在屏幕上的物理厘米数必须等于 Y 轴上的 1 个单位长度”
    
    为什么必须要它？
    默认情况下，matplotlib 会为了铺满整个软件窗口，自动把图形拉伸。你的圆形等高线就会被拍扁成椭圆
    
    """
    plt.axis('scaled')
    plt.colorbar()

    # # plt.contourf(x, y, zs)
    plt.show()


def _main():
    # test_np_where()
    # test_np_argmax()
    # test_np_argmax_axis()
    # test_np_zeros()

    # test_np_arange()
    # test_np_linespace()

    # test_np_meshgrid()
    # test_np_meshgrid_sparse()
    test_np_meshgrid_contourf()


if __name__ == '__main__':
    _main()
