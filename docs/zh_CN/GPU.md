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
cmake --build build-hip --target aprl aprl_gpu_backend_checks --parallel 4
ctest --test-dir build-hip -R '^gpu\.backend\.native$' --output-on-failure
APRL_USE_GPU=1 build-hip/aprl run.yaml
```

这里 `APRL_DEPENDENCY_PREFIX` 为站点已有的 APRL 依赖目录。DTK 编译和链接环境需要能找到与已装版本相符的 HSA 头文件、HIP 运行库及其依赖。本机共享 FFTW 目录提供头文件及非 PIC 静态库；构建 PIE 程序时用 `-DAPRL_VERIFY_FFTW_LIBRARY=/实际路径/libfftw3.so.3` 指定与头文件匹配的共享库。

NVIDIA CUDA（以计算能力 8.0 为例）：

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DAPRL_GPU_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-cuda --target aprl aprl_gpu_backend_checks --parallel 4
ctest --test-dir build-cuda -R '^gpu\.backend\.native$' --output-on-failure
APRL_USE_GPU=1 build-cuda/aprl run.yaml
```

运行前按站点分配设置设备可见性（HIP 为 `HIP_VISIBLE_DEVICES`，CUDA 为 `CUDA_VISIBLE_DEVICES`），并把同一设置传递给参与计算的进程。在正式 `aprl` 入口，每个 MPI 进程按节点内进程号依次选用可见设备，设备数少于本地进程数时轮流映射。单卡起步采用 1 MPI 进程。无可用设备或设备执行失败会报告错误。默认纯 CPU 构建不需要加速器工具链。

## 数值范围与数据移动

- Cowan 磁场核保留原九点模板、交错位置、PEC 奇偶延拓及调用者给出的上下端外层场。电场核只更新属于内部旋度循环的自由度。设备结果写回后执行原边界和 MPI 处理，因而同一步的物理边界修正、CPML 记忆及界面同步仍各走原有路径。
- 开放参考势保持每个目标的源累加顺序。源点少或同批目标很多时，一个线程处理一个目标；对至少 8,192 个源且同批少于 32,768 个目标的情况，两维线程先并行求各源到各目标的距离与势贡献，再按原顺序相加。分块中间数组至多 32 MiB。同一进程的源数组在八块边界采样之间驻留设备，目标最多每批 65,536 点。后续插值、抽样误差判据及回退保持原流程。
- 自洽粒子与场耦合使用同一份 x/z 三点电流权重公式。在每次固定点试算和最终回放中，GPU 按轨迹段输入顺序累加每个格面上的电流，包含 MPI 交界需要交换的电流。窄束可用最多 64 MiB 的稠密贡献表，弥散束走稳定排序。首轮轨迹预测和每轮残差检查只上传束团模板覆盖的小盒。释放半步、较长轨迹及触及边界的取场使用原 CPU 路径。
- 有限距离屏把每条已提交的轨迹段投到各像素，计算六分量 LW 加速度场，并按到达时间分箱。GPU 分块计算射线，每个像素与时间格按粒子原顺序求和。在具有 64 位有效尾数的主机上，跨多个时间格时用两个双精度数复现扩展精度的时钟运算。贴近舍入临界点、裁剪端点及特殊短脉冲交给主机原生扩展精度计算权重。分块上限为 262,144 条射线。屏仍输出含符号的时域电场和磁场，频谱在后处理计算。
- 主存保存权威场数组，每次场半步传输所需数据。Boris 粒子子步、外加场、自洽迭代的控制与收敛判断、CPML 记忆、移动窗、MPI 和 HDF5 输出由 CPU 执行。
- 原生校验对同一初态进行五步 CPU/GPU 比较，逐半步检查六个场分量与横向 CPML 记忆，覆盖两端有无外加层数据的四种组合；另一组用长双精度参考检查有正负源的库仑势。CPU 与 GPU 在数学上采用相同公式，参考势求和的浮点舍入可能不同。
