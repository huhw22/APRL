# CUDA 与海光 DTK 的混合推进

此分支从 APRL 2.1.1 的生产入口接入 GPU。设置 `APRL_USE_GPU=1` 后，Cowan 电磁场推进、开放横向参考势的直接求和、x/z 三点核的批量取场与沉积，以及有限距离 LW 辐射屏使用 GPU。程序在启动日志记录 0 号进程选中的后端和设备，在求解结束时打印各进程实际提交的 GPU 核总次数。GPU 构建也可以用 `APRL_USE_GPU=0` 运行 CPU 对照，默认值为 0。

## 构建与运行

沿用原有 MPI、并行 HDF5、FFTW3 和 yaml-cpp 的构建环境。GPU 构建需要 CMake 3.21 或以上。下面的命令从源码根目录执行。两个后端各用单独的构建目录，目标架构按实际设备设置。

海光 DTK 23.10.1（Z100L）示例：

```bash
source /public/software/dtk-23.10.1/env.sh
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release \
  -DAPRL_GPU_BACKEND=HIP -DCMAKE_HIP_COMPILER="$DTKROOT/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$DTKROOT" -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_PREFIX_PATH="$DTKROOT;/opt/hyhal;$APRL_DEPENDENCY_PREFIX;/public/archived/software/fftw-3.3.8"
cmake --build build-hip --target aprl aprl_gpu_backend_checks aprl_gpu_memory_budget aprl_gpu_predictor_checks --parallel 4
ctest --test-dir build-hip -L gpu --output-on-failure
APRL_USE_GPU=1 APRL_GPU_MEMORY_LIMIT_MIB=256 build-hip/aprl run.yaml
```

这里 `APRL_DEPENDENCY_PREFIX` 为站点已有的 APRL 依赖目录。DTK 编译和链接环境需要能找到与已装版本相符的 HSA 头文件、HIP 运行库及其依赖。本机共享 FFTW 目录提供头文件及非 PIC 静态库；构建 PIE 程序时用 `-DAPRL_VERIFY_FFTW_LIBRARY=/实际路径/libfftw3.so.3` 指定与头文件匹配的共享库。

NVIDIA CUDA（以计算能力 8.0 为例）：

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DAPRL_GPU_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-cuda --target aprl aprl_gpu_backend_checks aprl_gpu_memory_budget aprl_gpu_predictor_checks --parallel 4
ctest --test-dir build-cuda -L gpu --output-on-failure
APRL_USE_GPU=1 APRL_GPU_MEMORY_LIMIT_MIB=256 build-cuda/aprl run.yaml
```

运行前按站点分配设置设备可见性（HIP 为 `HIP_VISIBLE_DEVICES`，CUDA 为 `CUDA_VISIBLE_DEVICES`），并把同一设置传递给参与计算的进程。在正式 `aprl` 入口，每个 MPI 进程按节点内进程号依次选用可见设备，设备数少于本地进程数时轮流映射。单卡起步采用 1 MPI 进程。无可用设备或设备执行失败会报告错误。默认纯 CPU 构建不需要加速器工具链。

## 显存预算与迁移测试

`APRL_GPU_MEMORY_LIMIT_MIB` 是每个 MPI 进程可用的 APRL 设备数组总量，单位为 MiB（1 MiB = 1,048,576 字节），取正整数。首次使用 GPU 时读取一次，未设置时按设备可用空间运行。上面的 256 MiB 是小规模移植测试配置。迁移到较大 GPU 时，可按分配到的卡和实际网格调整上限；程序使用同一份物理输入。多进程共享一张卡时，各进程的预算会叠加。驱动上下文和 MPI、第三方库自行分配的显存要另留余量。启动日志给出设备总量、当时空闲量和每进程上限。

屏分块和部分临时工作区会随可用空间缩小。若连必需的网格数组也放不下，程序在超限申请发生前报出申请大小、其他数组占用和上限。求解结束的 `[gpu-resources]` 行中，`max_rank_array_peak_bytes` 是各进程 APRL 数组峰值中的最大值；`h2d_bytes` 和 `d2h_bytes` 是所有进程通过 APRL 传输接口上下卡的累计字节，各方向也有调用次数。

在新机器上，先用目标架构编译并在一张实际设备运行上述 `ctest -L gpu`。再用同一个小束团输入分别设置 `APRL_USE_GPU=0` 和 `1`，核对场屏 E/B、粒子过屏、能量账本和逐步迭代次数，记录峰值显存与进程总耗时。带屏和关屏的完整推进可以分别衡量辐射诊断与自洽推进的收益。运行较大生产输入时，按实际站点的 MPI、HIP/CUDA 和并行 HDF5 环境重建程序。

## 数值范围与数据移动

- Cowan 磁场核保留原九点模板、交错位置、PEC 奇偶延拓及调用者给出的上下端外层场。电场核只更新属于内部旋度循环的自由度。单进程移动窗支持在设备上衔接磁 CPML 和电场预览。多进程及需主机边界处理的路径按原有顺序写回相应场。
- 开放参考势保持每个目标的源累加顺序。源点少或同批目标很多时，一个线程处理一个目标；对至少 8,192 个源且同批少于 32,768 个目标的情况，两维线程先并行求各源到各目标的距离与势贡献，再按原顺序相加。分块中间数组至多 32 MiB，受每进程的剩余预算约束。可用空间不足一行时改走逐目标求和核，保留源点累加顺序。同一进程的源数组在八块边界采样之间驻留设备，目标最多每批 65,536 点。后续插值、抽样误差判据及回退保持原流程。
- 自洽粒子与场耦合使用同一份 x/z 三点电流权重公式。在每次固定点试算和最终回放中，GPU 按轨迹段输入顺序累加每个格面上的电流，包含 MPI 交界需要交换的电流。窄束可用最多 64 MiB 的稠密贡献表，弥散束走稳定排序。两者都先计入工作区需求，显存紧张时按原顺序拆分轨迹，最小批可在主机完成。首轮轨迹预测和每轮残差检查只上传束团模板覆盖的小盒。释放半步、较长轨迹及触及边界的取场使用原 CPU 路径。
- 有限距离屏把每条已提交的轨迹段投到各像素，计算六分量 LW 加速度场，并按到达时间分箱。GPU 分块计算射线，每个像素与时间格按粒子原顺序求和。在具有 64 位有效尾数的主机上，跨多个时间格时用两个双精度数复现扩展精度的时钟运算。贴近舍入临界点、裁剪端点及特殊短脉冲交给主机原生扩展精度计算权重。分块上限为 262,144 条射线。屏仍输出含符号的时域电场和磁场，频谱在后处理计算。
- 单进程守恒移动窗使用 Cowan 更新时，可在显存里直接把磁场推进结果接入零电流电场预览。入口条件、边界预览和正式提交的先后顺序与原算法一致。当前支持的磁 CPML 记忆可随窗口在卡上平移。需要主机可写数据、独立分阶段场诊断或跨进程交换的路径沿用相应同步逻辑。正式电场边界、MPI、HDF5 和自洽迭代控制仍使用原主机流程。
- 合格的粒子首次试算、后续试算可复用同一场步的设备起始状态和批量取场结果，在卡上计算守恒动量及位置。提交回放和扩展精度功账本仍能访问每个子步。多子步已支持无外场和单一均匀硬边二极磁铁，每个子步重新判定是否位于磁铁内。部分释放步、越界模板和其余暂不支持的多子步外场沿用原推进。日志报告实际采用了 GPU 轨道的试算数。
- 在整批试算端点仍驻留显存时，完全位于本进程物理区、已释放且与试算吻合的轨迹可以直接送入有序电流沉积。主机为每个待积分的区间发送一个四字节索引，GPU 从粒子的起点和终点重建网格交点及电流权重。需要裁剪或迁移的轨迹仍按原流程处理，混合批次按原先的粒子次序累加到同一个电流上。日志中的 `GPU resident current subsegments` 记录实际走设备重建的区间数。
- 在紧凑束团的固定点残差检查中，如果所有已推进粒子仍对应上一批设备轨迹的相同行，且插值模板完整位于本进程内，GPU 用这些端点重新计算电场轨迹积分和磁场中点插值的坐标。主机更新对应的小块网格场；插值结果回到主机参与原顺序的残差求和。程序报告 `GPU resident residual chords`，可据此区分实际复用的轨迹与常规取场。启动释放、近边界、跨进程或显存分片时按实际覆盖情况选择可用路径。
- 累计辐射屏按实例保留在显存，轨迹分批送入，输出时一次取回。屏或工作区较大时按预算分片。此前已向调用方返回的 `timeField()` 引用仍能看到后续累加。
- 原生校验对同一初态进行五步 CPU/GPU 比较，逐半步检查六个场分量与横向 CPML 记忆，覆盖两端有无外加层数据的四种组合；另一组用长双精度参考检查有正负源的库仑势。CPU 与 GPU 在数学上采用相同公式，参考势求和的浮点舍入可能不同。
