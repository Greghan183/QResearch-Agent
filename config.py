import os
from pathlib import Path
from dotenv import load_dotenv


class Config:
    """QResearch-Agent 模型配置管理。"""

    def __init__(self):
        # 加载 .env 文件
        env_path = Path(__file__).resolve().parent / ".env"
        load_dotenv(env_path)

        # DeepSeek 模型配置
        self.api_key = os.getenv("DEEPSEEK_API_KEY")
        self.base_url = os.getenv("DEEPSEEK_BASE_URL")
        self.model_name = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

        # 模型生成参数
        self.temperature = float(os.getenv("TEMPERATURE", "0"))
        self.timeout = int(os.getenv("TIMEOUT", "60"))

        # 验证配置
        self.validate()

    def validate(self):
        """检查配置是否合法。"""

        if not self.api_key or not self.api_key.strip():
            raise ValueError("未配置 DEEPSEEK_API_KEY")

        if not self.base_url or not self.base_url.strip():
            raise ValueError("未配置 DEEPSEEK_BASE_URL")

        if not self.model_name.strip():
            raise ValueError("模型名称不能为空")

        if not 0 <= self.temperature <= 2:
            raise ValueError("TEMPERATURE 必须在 0 到 2 之间")

        if self.timeout <= 0:
            raise ValueError("TIMEOUT 必须大于 0")

    def show(self):
        """显示当前配置，隐藏 API Key。"""

        print("====== QResearch-Agent 配置 ======")
        print(f"Model: {self.model_name}")
        print(f"Base URL: {self.base_url}")
        print(f"Temperature: {self.temperature}")
        print(f"Timeout: {self.timeout}s")
        print("API Key: 已配置")
        print("=================================")


if __name__ == "__main__":
    config = Config()
    config.show()
