# code-for-AR-CDE

# 文件夹

* EEG2Speech_try3_waveletTransform是私有数据集上涉及到的代码

* Semantics-EEG-Perception-and-Imagination-main是公共数据集上涉及到的代码

* 两者都是在9:1的训练集和测试集的切分比例下进行的对比

# 数据集

* EEG2Speech_try3_waveletTransform文件夹包含了本文自采数据集

* Semantics-EEG-Perception-and-Imagination-main的公共数据集和处理脚本按照文章[EEG-based BCI Dataset of Semantic Concepts for Imagination and Perception Tasks](https://www.nature.com/articles/s41597-023-02287-9)给出的操作即可，其中，1_epoch-save.py就是原文指定的操作脚本（原文有部分被试的数据是多个文件组成的，注意区分）

# 指标对比

* cal_ssim.py为对比结构相似性, cal_pcc.py为对比皮尔逊相关系数, cal_mcd.py为对比两个音频的MCD值, cal_new为对比STOI和PESQ值（在私有文件夹的根目录下，公共文件夹下对应的是在generated_images文件夹下）

# 运行说明

* 以EEG2Speech_try3_waveletTransform为例：<br>
(1)  训练分类器，即2_split_eeg_all_EVRNet_orign2_mamba2_1_final.py，这是文章提出的分类器对应的脚本，其余的SOTA模型均是以2_split_eeg_all_开头的.py脚本，对应于不同的模型<br>
(2)  训练生成模型，即4_cdiff_my_6_3.py，这是文章涉及的扩散模型对应的脚本，除了训练之外，还包括最后输出测试结果的代码<br>
(3)  将生成结果转换为音频，即3_img2wav.py，其中需要注意的是严格保证转换的原始数据和生成数据的对应<br>
(4)  同理，对于Semantics-EEG-Perception-and-Imagination-main的公共数据集操作原理也一致，就是需要注意相关参数按照各自文件夹下脚本对应的运行即可，同时保证每个被试下的原始数据和生成数据的对应<br>
