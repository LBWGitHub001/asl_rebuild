# MPG-LSD 与 DeepLSD 如何检测二维直线段

两种方法都能从单张图像提取普通直线段。MPG-LSD 关注如何跨尺度选择支持同一条直线的像素，DeepLSD 关注如何从图像中预测更可靠的局部几何信息。用于椭圆弧提取时，需要另外验证曲线的支持像素是否得到保留。

## 1　MPG-LSD 的多尺度感知分组

Wang 等人在 *Pattern Recognition* 149（2024）发表的 [MPG-LSD 原论文](https://doi.org/10.1016/j.patcog.2024.110286) 中，尺度指高斯平滑的标准差。平滑太弱时，量化噪声会干扰梯度方向，使长线断成短段。平滑太强又可能抹去细节。作者在图像空间和多个尺度之间聚合梯度方向相近的共线像素，生成候选线段，再进行多尺度细化与验证。跨尺度信息从像素分组阶段就参与检测。

[作者发布的演示程序](https://github.com/alubawzk/MPG-LSD) 以 `run_MPGLSD.m` 为入口，列出的环境为 64 位 Windows 和 MATLAB R2020a。作者明确限定代码仅供研究使用。

## 2　DeepLSD 的线段吸引场

[DeepLSD 原论文（CVPR 2023）](https://openaccess.thecvf.com/content/CVPR2023/papers/Pautrat_DeepLSD_Line_Segment_Detection_and_Refinement_With_Deep_Image_Gradients_CVPR_2023_paper.pdf) 用网络预测像素到附近线段的距离及线段方向，再将其转换成代理梯度幅值和角度，交给 LSD 等传统检测器。检测之外，还可以利用吸引场和可选的消失点约束优化已有线段。[官方实现](https://github.com/cvg/DeepLSD) 提供模型和线段细化模块。

## 3　本项目需要再跑 MPG-LSD 吗？

**默认复用 DeepLSD，需要补线时再启用 MPG-LSD。** 第 1 步配置了 `detect_lines=False`，只输出距离与方向。第 2 步的 `isArcSegment` 又要求区域两侧存在方向变化，因此普通直线需要独立的解码分支。新增的 [直线模块](../step02_asl/straight_lines.py) 按 [DeepLSD 官方解码器](https://github.com/cvg/DeepLSD/blob/main/deeplsd/models/deeplsd_inference.py) 用已有场产生代理梯度，执行 PyTLSD、NFA 与距离方向过滤，全程不重复运行网络。

在本项目 Hypersim ai_001_001 的 98 帧原图（1024 × 768）上，先对两种检测器分别统计，尚未排除 ASL 或相互去重。

| 检测分支 | 全部 | 至少 20 px | 至少 100 px | 邻帧像素支持率 |
|---|---:|---:|---:|---:|
| DeepLSD | 28,333 | 25,369 | 6,501 | 77.30% |
| MPG-LSD 本地适配 | 38,786 | 28,493 | 4,432 | 77.35% |

将至少 20 px 的线段栅格化成单像素宽，在按文件排序的 97 对相邻图像上双向投影。采用第 4 步的 5 cm 深度门和严格往返检查，计算合格落点中到目标同一检测器线掩膜不超过 2 px 的比例。对距同帧 DeepLSD 掩膜超过 2 px 的 MPG-LSD 像素单独统计，176,064 次有效投影中有 127,229 次得到邻帧支持（72.26%）。这是像素位置的跨帧重复性，未检查方向，也没有人工标注，不能用于宣称精度或召回率提高。

实际输出另做方向和位置联合去重。每条候选取 48 个采样点，参考线约每像素采样一次。联合距离平方为平面像素距离平方加上 `(2 sin(方向差) / sin(12°))²`，兼容起终点反向。至少半数样本距离小于 2.5 时视为重叠。先剔除与 DeepLSD 重叠的 MPG-LSD 候选，再剔除与保留 ASL 组重叠的普通线段。不会改写弧像素索引。该规则是工程启发式，可能保留局部近直的弯曲边缘。

**最终输出**　DeepLSD 23,406 条，MPG-LSD 补充 3,710 条，共 27,116 条逐帧二维线段。未进行跨帧线段身份关联。额外检测适合重视细部覆盖的实验，主流程默认采用计算量较小的 DeepLSD 分支。

## 4　复现和适配差异

[作者 C 源码](https://github.com/alubawzk/MPG-LSD/blob/main/mpglsd.c) 限研究使用，未打包到流水线源码。实验机已在 `output/research/MPG-LSD/` 缓存该文件和作者 README。其他机器可从作者仓库获取。适配器校验转 LF 后的 SHA-256，版本为 `37ae7666eb76f75c8f739bb11f41bc78916dab04d87c4c2b245d2c919d12a541`。

在 Linux 上用 GCC 编译临时副本，C 入口替代 MATLAB MEX，沿用 5 尺度、条件 3、log_eps=0，输出坐标减 1。原代码 ms_region_grow 读取未初始化的 temp_sumdx 和 temp_sumdy，首帧在 GCC -O2 下为零条、-O0 下为 262 条。适配器对每个待检查邻居将二者清零后再跨尺度累加，首帧两种优化等级均为 566 条。以上 MPG-LSD 数值来自修正后的版本，未与 MATLAB 二进制逐项校验。

在仓库根目录执行下列一条命令。两者都会刷新同一批普通直线文件，保留已有弧组。

```bash
python ASL_pipeline/run.py 2 --lines-only
python ASL_pipeline/run.py 2 --lines-only --mpg-source ASL_pipeline/output/research/MPG-LSD/mpglsd.c
```
