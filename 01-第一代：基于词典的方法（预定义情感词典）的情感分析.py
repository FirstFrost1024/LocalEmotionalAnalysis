# 情感词典
sentiment_dict = {
    "好": 1,
    "高兴": 2,
    "喜欢": 1.5,
    "悲伤": -2,
    "失望": -1.5,
    "糟糕": -1,
    "赢": 2,
}


def analyze_sentiment(text):
    words = text.split()  # 假设文本已经过分词
    score = 0
    for word in words:
        if word in sentiment_dict:
            score += sentiment_dict[word]
    return score



# 示例文本
text = "我 很 高兴 因为 我 喜欢 的 球队 今天 赢 了 比赛"

# 情感分析
sentiment_score = analyze_sentiment(text)

# 输出情感分析结果
if sentiment_score > 0:
    print("正面情感:", sentiment_score)
elif sentiment_score < 0:
    print("负面情感:", sentiment_score)
else:
    print("中性情感")
