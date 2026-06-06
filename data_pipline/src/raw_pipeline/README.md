# 电影场景匹配

## Step1: 剧本场景解析
scene_division.py ,GPT-4o进行场景分割

## Step2: 剧本与字幕匹配
match_scenario_bm25_bge.py, (Semantic + BM25) (环境:multimodel)

1. 滑动窗口（window_size=len(dialog)）遍历字幕文本
2. 提取窗口文本向量（SentenceTransformer：bge-m3）。
3. 计算语义相似度（cosine）、词面相似度（BM25）。
4. 按权重 α=0.8（语义相似度占0.8） 融合为综合得分。  Score = α·semantic_sim +(1−α)⋅bm25_sim
5. 每个 scenario 对应 top-K 匹配候选（含时间区间、相似度、匹配文本）


## Step3: 大模型验证与时间融合
check_compare.py 利用GPT-4o进行一致性判断：

1. 判断匹配的Top-K时间段是否和剧本的dialog匹配
2. 输出可靠匹配的时间范围

## Step4: 视频场景切分与时间对齐

clip_vidio_segment.py 首先将视频切成不同的场景段 (环境:multimodel)

1. 使用 CLIP-ViT-L/14 从视频抽帧（1 fps）并提取帧特征
2. 用 ruptures (Pelt + RBF) 进行语义变化检测 → 输出初步场景切分片段（根据视频场景变换的到视频切片）(penalty取2.5)

match_scenario_vidio_segment.py 时间对齐与合并

1. 对每个 scenario 的 [start_time, end_time]
2. 找出所有与其重叠的场景片段
3. 若某个片段中有 ≥50% 时间落入 scenario 区间 → 视为候选
4. 若多个候选累计覆盖 ≥60% 的 scenario → 合并为一段

## Step5: 视频关键帧提取

extract_scenario_clips_and_keyframes.py (threshold越小关键帧越多)
读取每个 scenario 的匹配时间段,使用 MoviePy 剪切视频片段,使用 TransNetV2 检测镜头边界并抽取关键帧 

## Step6: 筛选最优群像

group_with_bbx.py

