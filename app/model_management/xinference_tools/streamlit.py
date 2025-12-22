import streamlit as st

from .constants import model_types

model_name_suffix = "-custom"

# 获取模型注册信息

# 创建列布局
cols = st.columns([3, 4, 3, 2, 2])
# 选择模型类别
model_type = cols[0].selectbox("模型类别：", model_types)
