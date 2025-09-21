from openai import OpenAI
import re

API_KEY = "ollama"  #本地部署模型不需要api key，这里随便填写一个内容即可
API_ENDPOINT = "http://127.0.0.1:11434/v1/"   #这里写部署的本地deepseek模型地址
client = OpenAI(api_key=API_KEY, base_url=API_ENDPOINT)
text = "1+1等于几？"

def request_for_answer():
        response = client.chat.completions.create(
        model="deepseek-r1:14b",                               #模型名称
        messages=[
            {"role": "system", "content": "你是一个数学家，你将会帮助我解决问题"},       #提示词
            {"role": "user", "content": text}                  #输入内容
            ],
            stream=False
        )
        result = response.choices[0].message.content.strip().lower()    #strip() 方法会去除字符串两端的空白字符（包括空格、换行符 \n、制表符 \t 等）
                                                                        #choices[0]：选择第一个生成的文本（通常是唯一一个）。
                                                                        #message.content：获取具体的文本内容。
                                                                        #lower() 方法会将所有大写字母转换为小写，从而标准化文本，方便后续处理。
        return result
        
def clean():
    word = request_for_answer()
    clean_word = re.sub(r"<think>.*?</think>", "", word, flags=re.DOTALL).strip()
    return clean_word
def main():
    
    print("----------以下为原始输出----------",end='\n')
    print(request_for_answer(),end='\n')
    print("----------以下为清洗后输出----------",end='\n')
    print(clean())
    
if __name__ == "__main__":
    main()
    