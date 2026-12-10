# 双边质量匹配学习台

输入两组加权嵌入，计算连续概率耦合。单个点原质量 a、b 是各自可用上限；记录可选给出需要匹配的总质量 mass，缺省为两侧可用总量的较小值（完全匹配）。匹配部分之外的质量按原身份保留为未匹配，两侧不做截断后再归一。

成本为嵌入平方距离乘正尺度，熵正则约定为每条边质量乘其自然对数减质量。求解只对真实已匹配边使用成本与熵正则：不引入额外虚拟点，未匹配质量的身份不会改变目标。学习器根据最优耦合学习成本尺度，使用带动量更新；未收敛的批次不发布更新。数据并行进程负责不同完整问题。

需要 Python 3.9+、C++20 和 Make，无第三方运行时依赖。本机验证为 Mac16,10 ARM64、16 GiB。ASan 使用可加载动态运行库的 Python 3.11。

```sh
make check
make bench
make sanitize
make sanitize-linux
python3 masslab.py fixture > demo.ndjson
python3 masslab.py fixture --mass 0.7 > partial.ndjson
python3 masslab.py solve partial.ndjson --chunk 1
python3 masslab.py report partial.ndjson
python3 masslab.py train partial.ndjson --workers 2 --save model.json
python3 masslab.py train partial.ndjson --model model.json
```

每行严格 JSON 对象，字段为 id、x、y、a、b、epsilon，可选 mass。x 和 y 为同维有限实数矩阵。a、b 为严格正有限质量向量；其各自总量为该侧的可用上限，两侧总量可以不同。epsilon 为正正则强度。mass 为需要匹配的总质量，须为 0 到 min(两侧总量) 之间。行必须以换行结束，UTF-8 字节可任意分块，重复对象键报错。

部分匹配的求解输出质量矩阵、两侧剩余质量、总质量、完整目标、势、残差、饱和计数和收敛状态：

- mass 为 0 时耦合为空，目标为 0，两侧剩余即为全部可用量。
- mass 为 0 与两侧可用量之间时，每行/列不超过其原质量，未饱和点可以任意承接质量，剩余按原身份保留。
- mass 等于 min(两侧总量) 时两侧中较小的一侧全部饱和；若两侧总量相同则即是原完全匹配问题。
- mass 超过任一侧总量、为负或非有限时报错；容量恰好饱和（某行或某列达到上限）与剩余质量都单独可见。

未收敛结果可诊断，不能用于训练。基线限制为完整稠密成本和正质量边际。
