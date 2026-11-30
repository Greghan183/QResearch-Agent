"""会话状态：只保存成功完成的问答，保留最近若干轮。"""
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from prompts import DOMAIN_PROMPT
from llm_client import ModelError


class ChatSession:
    def __init__(self, client, system_prompt=DOMAIN_PROMPT, max_turns=6):
        if max_turns < 1:
            raise ValueError('max_turns 必须大于 0')
        self.client = client
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.history = []

    def clear(self):
        self.history.clear()

    def _messages(self, question):
        if not question.strip():
            raise ValueError('问题不能为空')
        return [SystemMessage(content=self.system_prompt), *self.history,
                HumanMessage(content=question)]

    def _commit(self, question, answer):
        if not answer.strip():
            raise ModelError('模型未返回有效回答')
        self.history.extend([HumanMessage(content=question), AIMessage(content=answer)])
        self.history = self.history[-2 * self.max_turns:]

    def ask(self, question):
        answer = self.client.invoke(self._messages(question)).text
        self._commit(question, answer)
        return answer

    def ask_stream(self, question):
        messages = self._messages(question)
        parts = []
        for text in self.client.stream(messages):
            parts.append(text)
            yield text
        # 只有迭代正常结束才写入历史；失败或取消不留下半截会话。
        self._commit(question, ''.join(parts))
