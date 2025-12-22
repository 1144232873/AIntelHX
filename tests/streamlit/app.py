import streamlit as st

# 设置页面标题
st.title("Streamlit 简单前后端交互Demo")

# 在网页上显示一些文字
st.write("请输入一些文本，我们将返回其长度和大写版本。")

# 用户输入文本
user_input = st.text_input("请输入文本")

# 如果有输入
if user_input:
    # 计算输入文本的长度
    text_length = len(user_input)

    # 将文本转换为大写
    uppercase_text = user_input.upper()

    # 显示处理结果
    st.write(f"你输入的文本长度是: {text_length} 字符")
    st.write(f"你输入的文本的大写版本是: {uppercase_text}")
