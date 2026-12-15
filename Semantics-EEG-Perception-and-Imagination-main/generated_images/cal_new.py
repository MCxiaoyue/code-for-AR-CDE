from pystoi import stoi
from pesq import pesq
import numpy as np
import soundfile as sf  # 用于读取音频文件 (需安装: pip install soundfile)

# 初始化变量来存储总分和计数
total_stoi = 0
total_pesq = 0
count = 0

# 存储所有分数的列表（方便计算标准差）
stoi_values = []
pesq_values = []

# 设定采样率（根据你的实际音频调整，通常是 16000Hz）
fs = 16000

for i in range(0, 10):
    ref_path = f"./19_1/{i}.wav"  # 参考音频（干净/原始语音）
    deg_path = f"./results/19_1/{i}_.wav"   # 待评估音频（合成/处理后语音）

    try:
        # 读取音频数据 (确保两段音频是单声道且采样率一致)
        ref, _ = sf.read(ref_path)
        deg, _ = sf.read(deg_path)

        # 如果音频长度不一致，截取较短的长度进行对齐
        min_len = min(len(ref), len(deg))
        print(len(ref))
        print(len(deg))
        ref = ref[:min_len]
        deg = deg[:min_len]

        # 计算 STOI 分数 (范围 0~1，越接近1越好)
        stoi_score = stoi(ref, deg, fs, extended=False)

        # 计算 PESQ 分数 (范围 -0.5~4.5，越高越好。'wb'代表宽带模式)
        # 如果是8kHz的电话音质，可以将 'wb' 改为 'nb'
        pesq_score = pesq(fs, ref, deg, 'wb')

        print(f"索引 {i}:")
        print(f"STOI Score: {stoi_score:.4f}")
        print(f"PESQ Score: {pesq_score:.4f}")
        print('==============================')

        # 累加并记录分数
        total_stoi += stoi_score
        total_pesq += pesq_score
        stoi_values.append(stoi_score)
        pesq_values.append(pesq_score)
        count += 1

    except Exception as e:
        print(f"处理索引 {i} 时发生错误: {e}")

# 计算平均分和标准差
if count > 0:
    average_stoi = total_stoi / count
    average_pesq = total_pesq / count

    std_stoi = np.std(stoi_values)
    std_pesq = np.std(pesq_values)

    print(f"\n平均 STOI 值: {average_stoi:.4f} (标准差: {std_stoi:.4f})")
    print(f"平均 PESQ 值: {average_pesq:.4f} (标准差: {std_pesq:.4f})")
else:
    print("没有成功计算出任何指标。")