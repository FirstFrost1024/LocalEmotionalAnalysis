from deepface import DeepFace  

#所需的模型会自动下载，下载到C:\Users\Administrator\.deepface\weights文件夹下（需将Administrator改为自己的用户名））
# 图片路径列表  
image_paths = ['others/1.png', 'others/2.png', 'others/3.png', 'others/4.png', 'others/5.png', 'others/6.png']  

# 对每张图片进行情感分析  
for image_path in image_paths:  
    # 使用DeepFace的analyze函数进行情感分析  
    analysis = DeepFace.analyze(image_path, actions=['emotion'])  
    
    # 获取情感分析结果
    for result in analysis:
        emotion = result['dominant_emotion']
        confidence = result['emotion'][emotion]

        # 输出结果  
        print(f"The dominant emotion of the image {image_path} is predicted to be {emotion} with a confidence of {confidence:.2f}")
