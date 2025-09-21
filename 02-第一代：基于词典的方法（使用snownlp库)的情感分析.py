#pip install snownlp
from snownlp import SnowNLP

# 示例文本
text = "今天山东鲁能表现真的很棒，我非常开心。"

# 使用snownlp进行情感分析
s = SnowNLP(text)

# 输出情感得分（0-1之间，接近1表示正面情感，接近0表示负面情感）
print("情感倾向：", s.sentiments)
