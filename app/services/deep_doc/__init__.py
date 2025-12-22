"""
解析文档，对文档进行深度理解
    1.OCR，支持将图片、PDF识别为文本
    2.TSR，表格结构识别
    3.布局识别（Layout recognition），版面分析
    4.NER，命名实体识别

    0.parser 解析器，解析提取出文档，提取表格、段落、表格等
    上述功能都是为parser服务的，parser负责解析文档，并拆分为chunk.

"""
