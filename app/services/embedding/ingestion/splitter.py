# Splitter（文本分片）
#
# 将长文本按照一定策略切分成较小的片段，保证每个片段的完整性。
# 两种策略：
# EnhanceRecursiveCharacterTextSplitter：自动基于分隔符进行递归切分；
# FixedRecursiveCharacterTextSplitter：允许用户指定分割标识符和最大长度。
