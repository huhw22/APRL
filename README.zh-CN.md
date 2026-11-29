# APRL——洛伦兹参考系中的加速器粒子与辐射

[English](README.md)

**GPU 独立测试版（2026-11-29）。** [验证范围和用法](docs/releases/gpu-test-20261129.md)

当前发行版为 **APRL 2.1.1**（`v2.1.1`）。虚拟屏记录粒子加速度辐射的时域电场和磁场，频谱可离线计算。开放边界参考电势由多个 MPI 进程分担，自洽残差所需的逐粒子取场由 OpenMP 线程并行计算。[发行说明](docs/releases/2.1.1.md) · [十万电子束团启动示例](examples/beam_cpml_100k/README.zh-CN.md)

APRL 的英文全称为 **Accelerator Particles and Radiation in Lorentz
Frames**。APRL 是采用 C++/MPI 实现的加速器粒子与辐射模拟程序，主可执行
文件为 `aprl`。电磁推进直接使用国际单位制 E/B；标量势和矢量势不属于时间推进
状态。

本研究分支增加可选的 CUDA 和海光 DTK 加速，覆盖 Cowan 场推进、部分自洽粒子试算、守恒沉积、开放参考势和时域辐射屏，可按 MPI 进程限制设备数组显存。[构建、运行和验证说明](docs/zh_CN/GPU.md)

## 粒子时间推进与沉积形状

本分支通过 `mesh.source_time_integrator` 选择时间推进。支持条件内的单 MPI、移动 Cowan 和匹配的 x/z 三点形状优先使用显式交错 Boris。

| 设置 | 推进方式 | 使用范围 |
|---|---|---|
| `auto` | 优先使用显式交错 Boris | 支持条件以外用原容差中点法 |
| `staggered-boris` | 整时刻取自场，提交一次电流，并可对子步中的已知外场细化 | CPU 多 MPI 配普通屏，GPU 单 MPI，匹配的 x/z 三点形状 |
| `midpoint-two` | 每个有活动粒子的场步固定两轮中点试算 | 能量交换对照 |
| `midpoint-converged` | 按原力和做功容差迭代 | 严格中点对照和旧卡兼容 |

旧卡省略时间推进方式时沿用原容差的 `midpoint-converged`，包括写有 `particle_coupling: conservative-source` 的卡。新卡可显式设置 `source_time_integrator: auto`，在支持的配置下优先使用交错 Boris。若未指定旧耦合键，单独启用 `undulator_particle_pusher: forward-analytic` 也会采用自动选择。解析后的模式写入运行清单。三点形状 `linear-binomial3` 是默认，五次补偿 `quintic-compensated` 适用于中点法。

FEL 辐射计算按场屏相位、绝对带能和增益检验分辨率。若关注实验室系电子微小的平均净失能，需单独做加密对照。计算系做功残差衡量的是离散轨迹与沉积电流的功交换一致性。

```yaml
mesh:
  field_solver: cowan-z
  source_time_integrator: auto
  longitudinal_shape: linear-binomial3  # 备选 quintic-compensated
  # 省略此项时随纵向核选择默认值。
  # transverse_x_shape: linear-binomial3
  current_filter: none
  self_field_feedback: true
```

两类推进共用 Cowan 移动窗、配套参考供场、held 固定面 HDF5 输入和电荷匹配的电流沉积。要求更多粒子采样时，显式推进用整数时刻的自场半踢围住外场子步，网格仍推进一次。CPU 多 MPI 或多子步的显式路径支持原生场屏与普通粒子屏。在 GPU 上，单个平面波荡器的多子步外场在卡上计算。虚拟 LW 屏、五次补偿或粒子子步功账本使用中点推进。

上面只是算法设置；完整工况从[示例卡](config/example.yaml)开始，按实际束流设置网格、磁铁和探测器。
使用 `aprl --version` 确认程序版本，使用 `aprl --help` 查看推进选项。

## 已测试的适用结论与限制

软件能构建、运行和安装，与某一物理工况达到精度要求分别判断。这里保留适用结论，不堆放完整图集。

| 测试范围 | 可采用的结论 | 必须保留的限制 |
|---|---|---|
| 真空传播、CPML、短漂移和冷电荷束团 | 数值与诊断路径有相应参考/回归；冷球膨胀以同一相对论球壳理论按实际逐粒子过面事件取样。 | 网格、时间步、边界位置与宏粒子采样仍需按工况收敛，不提供跨工况统一误差界。 |
| 两份独立100k单位电子输入的自洽弯铁辐射 | 在有限时间窗、坐标、孔径及场定义相同时，两方法与规定轨迹LW参考符合良好；三点核完整固定lab管残差约−0.262%/−0.313%。 | 含近场全平面强度、避束孔径辐射、轴上频谱和全频账本是不同口径；旧LW不是自洽实际世界线的精确参考。 |
| 独立随机输入、w≈355的六段FEL | 修正加载后，已识别的纵向相位复制导致的启动增强被消除；可使用两方法开展增长与Puffin对照。 | 完整固定lab账本残差仍为三点核**26.51%**、五次补偿**37.56%**，不能宣称本版本已实现该FEL工况的lab能量闭合或普适饱和精度。 |
| 辐射统计 | 原始E/B可以与包含速度近场的理论对照，偏离束流区域可单独检验辐射场。 | 尚无普遍可靠的自动近场扣除；单个前向频段能量不能代替完整能量账本。 |

随机PIC基线应独立采样六维相空间，不沿z克隆相同横向相空间。宏粒子权重不存在通用的已验上限；
w≈355仅是当前测试的资源取舍，不能宣称保留一电子一宏粒子的噪声。完整收支必须保留有符号端口、侧流、
时间端盖、粒子输运及实记源/数值通道；计算系离散加和闭合不等于lab物理闭合。

版本范围与复现入口见[发行说明](docs/releases/2.1.1.md)、[发布验收](docs/releases/2.1.0.md#构建与核验)和[发布审计](docs/zh_CN/RELEASE_AUDIT.md)。

## 适用范围

2.1 版本保留并提供以下计算路径：

- 相对论粒子与 Maxwell 场自洽推进；
- 沿指定 z 轴的 Cowan/CKC 可控色散传播；
- 紧凑 CFS-CPML 场边界和满足电流连续性的粒子开放边界；
- 由 Lorentz 变换接入的实验室系解析磁元件；
- HDF5 粒子输入、确定性高斯测试输入和基于官方 SDDS 库的 Elegant SDDS5
  转换；
- 不进入模拟内核的独立多谐波 quiet-start/SASE shot-noise 束团生成器；
- 固定实验室系场探测面与粒子探测面；
- 可在独立分析服务器运行的场面频谱、偏振、相干性和能量后处理；
- 用于少量粒子验证的轨迹辐射工具，以及可选的全局能量账本。

当前未实现 Cowan/CPML 上的通用 TF/SF 激光或种子场注入。依赖该边界源的
seeded-FEL 与 laser-modulation 计算不属于已验证范围。

## 数值模型

- E/B 在交错 Yee 网格上以国际单位制推进。
- 默认 `cowan-z` 格式消除轴向真空传播的相位误差；标准 Yee 格式用于回归。
- 2.1 首选 `conservative-source` 能量守恒耦合配合 `linear-binomial3`
  纵向三点核；另一个可选方法为五次补偿。用户输入中的 Boris、线性核和七点核会被拒绝。
  外磁处理仍保留原有子步骤。
- HDF5-v4 固定实验室面输入可选原有同步、冻结三维直线推进和冻结横向（held）
  三种启动方式。高 boost 回推使大量粒子落出有限横向网格时，推荐优先测试
  held；这不是出口场或辐射已收敛的声明，详见
  [启动方式与适用范围](docs/zh_CN/FROZEN_LAB_PLANE_TEST.md)。
- 初始粒子自场由分布式 CIC 相对论 Poisson 求解生成，并通过离散 Gauss 约束
  检查。
- 网格仅由整数单元数和单元尺寸定义；物理尺寸与 MPI 薄层偏移不依赖浮点单元
  计数。
- CPML 内表面同时是物理粒子边界。物理轨迹在该处终止，轻量且不输出的载流子
  在吸收层内完成连续电流衰减。
- 实验选项 `mesh.ballistic_outside_transverse: true` 保留横向物理区外的粒子，
  使其无场漂移，并在入框后沉积裁剪后的电流轨迹。初始 Poisson 自场通常纳入
  物理区内粒子；可选的一次性求解还可纳入横向 CPML 内粒子。这是有限窗口
  近似，不保证全局 Gauss 约束或能量闭合；详见
  [边界注入限制](docs/zh_CN/PARTICLE_OPEN_BOUNDARY.md)。

## 辐射计算流程

主要辐射输出为固定实验室系场探测面。正式运行保存原始自洽 Maxwell 场；解析
磁元件场不写入探测器文件。

场分析支持两条路径：

1. 直接分析原始场面，其中保留粒子束缚场；
2. 根据探测器左侧弹道参考记录或同位置粒子面，重构并扣除匀速粒子本底后分析。

粒子本底在 E/B 振幅层面扣除，随后计算 Poynting 功率和谱能量。弹道参考区不得
与磁作用区重叠。完整轨迹仅用于少粒子验证，不作为大规模宏粒子计算的主要输出。

独立后处理程序如下：

| 程序 | 功能 |
|---|---|
| `field_reconstruction` | 重构并扣除匀速粒子本底场 |
| `field_plane_analysis` | 计算角谱、能谱、Stokes 量和相干性 |
| `trajectory_radiation` | 根据少量粒子实验室系轨迹计算远场 |
| `field_power_compare` | 对实验性粒子退休路线执行信号/基线振幅比较 |
| `energy_closure` | 比较粒子面动能变化与场面辐射能量 |
| `energy_ledger_report` | 汇总运行时粒子/场能量账本 |

## 输入与输出

- 输入卡采用严格校验的 YAML 映射，未知键直接报错。
- 粒子输入采用版本化 HDF5，保存 SI 坐标、归一化固有速度、稳定粒子标识和正的
  相对宏粒子权重。
- 每次运行生成 YAML 清单，并在全部科学 HDF5 中写入统一的 `run_id`、配置摘要、
  源码版本和清单路径。
- 默认禁止覆盖已有科学输出；整体替换必须显式设置 `output.overwrite: true`。
- 探测器和能量账本仅由 MPI rank 0 写入；可选轨迹输出采用每 rank 一个文件。

## 运行模式

`runtime.mode: interactive` 用于本地测试，支持协调处理 SIGINT/SIGTERM 并关闭为
可读取的不完整输出。`runtime.mode: throughput` 用于批处理集群，关闭信号轮询和
周期耐久刷新。未启用的诊断不分配缓冲、不打开文件，也不进入对应通信路径。

可选资源监测器输出内存与文件规模估计、校准秒/步、运行进度、实测峰值驻留内存
和墙钟时间，格式可直接由批处理日志收集。

## 数值验证要求

必需回归测试覆盖配置读取、Lorentz 变换、Elegant 事件重构、Boris 收敛、离散
电荷连续性、Cowan 色散、CPML 反射、MPI 一致性、探测器与停止条件、HDF5 兼容、
输出保护、两条场分析路径和运行时能量账本数据链路。

回归通过只表示软件接口与数值路径一致，不表示具体物理问题已经收敛。正式结果
必须扫描场网格和时间步、宏粒子数、粒子子步、CPML 厚度与反射、横向孔径、探测
时间窗、初始场边界距离和能量账本残差。实验性粒子退休路线默认关闭，并要求匹配
零辐射基线。

## 构建与测试

在联网机器上可把 APRL、启用 zlib 压缩的 parallel HDF5 和 yaml-cpp 一次性安装到项目内的自包含前缀；超算默认复用平台 MPI：

```bash
./install_online.sh --profile full
```

联网安装的大文件默认使用 CMake、zlib 与 HDF Group 官方下载站点，不依赖
GitHub release；下载内容均经过固定 SHA-256 校验并缓存以供重复安装。

安装程序读取当前系统和 MPI 环境，校验固定版本源码，在同一 MPI 下构建
parallel HDF5，并给可执行文件写入相对 RPATH。共享文件系统中只需保留一份
`aprl-runtime`。没有平台 MPI 的单节点工作站可使用底层
`./install.sh --bootstrap-deps --bundle-mpi` 路线。

已有完整系统依赖时仍可直接构建：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=mpic++ -DBUILD_TESTING=ON
cmake --build build -j
cmake --build build --target verify_required
mkdir demo-2.1
cp config/example.yaml demo-2.1/run.yaml
./build/uniform_lab_plane_bunch_generator --output demo-2.1/particles.h5 \
  --length-m 1e-6 --current-A 0.001 --central-momentum-MeV-c 2 \
  --emit-x-m 1e-12 --emit-y-m 1e-12 --beta-x-m 1 --beta-y-m 1 --sigma-dp 0
(cd demo-2.1 && ../build/aprl run.yaml)
```

多 rank 粒子输入默认要求 parallel HDF5。完整依赖、安装和集群运行流程见下列说明。

## 中文文档

### 运行与文件规范

- [构建、转换与运行](docs/zh_CN/BUILD_AND_RUN.md)
- [安装、卸载与依赖维护](docs/INSTALLATION.md)
- [YAML 输入卡规范](docs/zh_CN/YAML_CONFIGURATION.md)
- [粒子 HDF5 输入规范](docs/zh_CN/PARTICLE_INPUT_HDF5.md)
- [独立 SASE 初始束团生成器](docs/zh_CN/SASE_BUNCH_GENERATOR.md)
- [运行身份与覆盖保护](docs/zh_CN/RUN_PROVENANCE.md)
- [实验室系探测器 HDF5 输出](docs/zh_CN/DETECTOR_OUTPUT_HDF5.md)
- [实验室系轨迹 HDF5 输出](docs/zh_CN/TRAJECTORY_OUTPUT_HDF5.md)

### 数值方法

- [Cowan-z Maxwell 内核与 CPML 边界](docs/zh_CN/MAXWELL_COWAN_CPML.md)
- [满足 Gauss 约束的初始粒子自场](docs/zh_CN/INITIAL_SELF_FIELD.md)
- [粒子子步进](docs/zh_CN/PARTICLE_SUBCYCLING.md)
- [考虑 CPML 的粒子开放边界](docs/zh_CN/PARTICLE_OPEN_BOUNDARY.md)
- [场探测面的弹道参考区](docs/zh_CN/FIELD_DETECTOR_REFERENCE.md)

### 辐射与能量分析

- [粒子本底场重构](docs/zh_CN/FIELD_RECONSTRUCTION.md)
- [场面频谱与相干性分析](docs/zh_CN/FIELD_PLANE_ANALYSIS.md)
- [粒子轨迹远场工具](docs/zh_CN/TRAJECTORY_RADIATION.md)
- [粒子/场能量闭合诊断](docs/zh_CN/ENERGY_CLOSURE.md)
- [运行时粒子/场能量账本](docs/zh_CN/ENERGY_LEDGER.md)
- [实验室系能量诊断](docs/zh_CN/LAB_FRAME_ENERGY_DIAGNOSTICS.md)
- [实验性粒子退休与功率比较](docs/zh_CN/FIELD_POWER_COMPARISON.md)

### 测试与发布状态

- [测试框架](docs/TESTING.md)
- [数值验证记录](docs/zh_CN/VALIDATION.md)
- [发布状态与生产计算要求](docs/zh_CN/RELEASE_AUDIT.md)

示例输入位于 [`config/`](config/) 和 [`postprocess/`](postprocess/) 目录。
