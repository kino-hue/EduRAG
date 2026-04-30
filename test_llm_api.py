import os
import asyncio
from openai import AsyncOpenAI
from dotenv import load_dotenv

async def test_minimax():
    # 1. 自动从环境变量读取 Key
    # 请确保你已经在终端执行了：export OPENAI_API_KEY="你的Key" 
    # 或者 Windows 下执行了：set OPENAI_API_KEY="你的Key"
    load_dotenv()  # 加载 .env 文件中的环境变量
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        print("❌ 错误：未在环境变量中找到 OPENAI_API_KEY")
        return

    print(f"开始测试... 使用 Key: {api_key[:6]}******")

    # 2. 初始化客户端 (按照你 config.yaml 里的配置)
    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://api.minimaxi.com/v1",
        timeout=60.0 # 设置长一点的超时时间
    )

    try:
        print("正在发送请求到 MiniMax...")
        response = await client.chat.completions.create(
            model="MiniMax-M2.7",  # 对应你 config 里的模型
            messages=[
                {"role": "user", "content": "你好，这是一条测试消息，请回复‘收到’。"}
            ],
            temperature=0.7
        )
        print("\n✅ 测试成功！")
        print(f"模型回复: {response.choices[0].message.content}")
        
    except Exception as e:
        print("\n❌ 测试失败！")
        print(f"错误类型: {type(e).__name__}")
        print(f"具体错误信息: {e}")

if __name__ == "__main__":
    asyncio.run(test_minimax())