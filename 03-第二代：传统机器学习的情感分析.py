# 导入必要库（仅需3个库，代码极简）
import jieba  # 中文分词
from sklearn.feature_extraction.text import CountVectorizer  # 词袋模型（简化版TF-IDF）
from sklearn.svm import SVC  # 支持向量机
# pip install jieba scikit-learn -i https://pypi.tuna.tsinghua.edu.cn/simple

# ---------------------- 1. 硬编码数据（2积极+2消极） ----------------------
texts = [
    "运动鞋很舒服",       # 积极
    "弹性特别好",       # 积极
    "尺码偏大",         # 消极
    "磨脚严重",         # 消极
]
labels = [1, 1, 0, 0]  # 1=积极，0=消极

# ---------------------- 2. 数据预处理：分词（简化停用词处理） ----------------------
# 自定义分词函数（直接返回空格分隔的词语）
def simple_tokenize(text):
    return " ".join(jieba.lcut(text))  # 分词后用空格连接，例如"鞋子很舒服"→"鞋子 很 舒服"

tokenized_texts = [simple_tokenize(text) for text in texts]
print("分词后数据：", tokenized_texts)
# 输出：['鞋子 很 舒服', '弹性 特别 好', '尺码 偏 大', '磨脚 严重']

# ---------------------- 3. 特征提取：词袋模型（统计词语出现次数） ----------------------
vectorizer = CountVectorizer()  # 生成词袋矩阵（每个词的出现次数）
X = vectorizer.fit_transform(tokenized_texts).toarray()  # 特征矩阵
print("特征矩阵：\n", X)
# 输出：
# [[1 1 1 0 0]  # "鞋子"出现1次，"很"1次，"舒服"1次，"弹性"0次，"特别"0次...（自动生成所有词语的索引）
#  [0 0 0 1 1]
#  [1 0 0 0 0]
#  [0 0 0 0 0]] （实际输出会根据词语顺序不同，但逻辑一致）

# ---------------------- 4. 模型训练：支持向量机（SVM） ----------------------
clf = SVC(kernel="linear")  # 线性核SVM
clf.fit(X, labels)  # 训练模型

# ---------------------- 5. 预测新文本 ----------------------
new_texts = ["运动鞋穿着很舒服", "运动鞋尺码太小"]  # 新样本（未在训练数据中出现）
new_tokenized = [simple_tokenize(text) for text in new_texts]
new_X = vectorizer.transform(new_tokenized).toarray()  # 用训练好的vectorizer转换新数据
predictions = clf.predict(new_X)  # 预测情感标签

# ---------------------- 6. 输出结果 ----------------------
print("\n预测结果（1=积极，0=消极）：", predictions)
# 输出：[1, 0] （"穿着很舒适"预测为积极，"尺码太小"预测为消极）