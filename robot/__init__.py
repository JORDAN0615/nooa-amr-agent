"""NOOA × MIC-732 AMR。"""

# litellm 查不到「deepseek-v4.1-flash」的價格表時，會在畫面印「Provider List: https://docs.litellm.ai/docs/providers」，
# 然後自己接住那個錯誤，呼叫照常成功。只是雜訊：所有從 robot 開始的程式（agent、simple_nav、object_nav…）都關掉。
try:
    import litellm

    litellm.suppress_debug_info = True
except ImportError:
    pass
