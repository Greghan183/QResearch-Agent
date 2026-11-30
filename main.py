"""QResearch-Agent V0.1.0 终端入口。"""
from chat import ChatSession
from llm_client import LLMClient, ModelError


def main():
    try:
        session = ChatSession(LLMClient())
    except (ValueError, ModelError):
        print('初始化失败：请运行 python config.py 检查配置，并确认模型参数受到服务商支持。')
        return 1
    streaming = True
    print('QResearch-Agent V0.1.0 | 量子计算科研助手')
    print('当前为无检索问答，回答可能不准确，文献和实验结果需人工核实。')
    print('/clear 清空会话 | /sync 同步模式 | /stream 流式模式 | /exit 退出')
    while True:
        try:
            question = input('\n你：').strip()
        except (EOFError, KeyboardInterrupt):
            print('\n再见。')
            break
        if not question:
            continue
        if question == '/exit':
            break
        if question == '/clear':
            session.clear()
            print('会话已清空。')
            continue
        if question in ('/sync', '/stream'):
            streaming = question == '/stream'
            print('已切换为' + ('流式' if streaming else '同步') + '模式。')
            continue
        try:
            print('助手：', end='', flush=True)
            if streaming:
                for text in session.ask_stream(question):
                    print(text, end='', flush=True)
                print()
            else:
                print(session.ask(question))
        except ModelError as exc:
            print(f'\n[调用失败] {exc}；本轮未写入历史。')
        except KeyboardInterrupt:
            print('\n[已取消] 本轮未写入历史。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
